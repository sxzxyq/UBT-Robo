import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo, PointCloud2, PointField
from sensor_msgs_py import point_cloud2
from cv_bridge import CvBridge
import message_filters
import numpy as np  # 核心依赖

class DepthToPointCloudNode(Node):
    def __init__(self):
        super().__init__('depth_to_pointcloud_node')
        self.get_logger().info('Initializing Optimized Depth to PointCloud Node...')
        
        # 声明参数
        self.declare_parameter('camera.depth_scale', 1000.0)
        
        self.bridge = CvBridge()
        self.camera_info_received = False
        
        # 缓存网格坐标，避免每帧重复计算
        self.u_map = None
        self.v_map = None
        
        self.depth_sub = message_filters.Subscriber(self, Image, '/camera/depth/image_raw')
        self.info_sub = message_filters.Subscriber(self, CameraInfo, '/camera/depth/camera_info')
        
        self.time_synchronizer = message_filters.ApproximateTimeSynchronizer(
            [self.depth_sub, self.info_sub], 
            queue_size=10, 
            slop=0.1
        )
        self.time_synchronizer.registerCallback(self.synchronized_callback)
        
        self.publisher = self.create_publisher(PointCloud2, '/camera/depth/points', 10)

    def synchronized_callback(self, depth_msg, info_msg):
        if not self.camera_info_received:
            self.get_logger().info('First synchronized messages received.')
            self.camera_info_received = True

        try:
            # 1. 获取参数
            fx = info_msg.k[0]
            fy = info_msg.k[4]
            cx = info_msg.k[2]
            cy = info_msg.k[5]
            depth_scale = self.get_parameter('camera.depth_scale').get_parameter_value().double_value

            # 2. 将ROS图像转换为OpenCV图像 (NumPy数组)
            # 使用 copy() 确保数组内存连续，提高NumPy性能
            depth_image = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='16UC1').copy()

            # 3. 初始化坐标网格 (只在分辨率改变或第一次运行时计算)
            height, width = depth_image.shape
            if self.u_map is None or self.u_map.shape != (height, width):
                self.u_map, self.v_map = np.meshgrid(np.arange(width), np.arange(height))

            # ======================= 核心优化：向量化运算 =======================
            # 这里的操作是 C 语言级别的速度，没有 Python for 循环
            
            # 转换深度为浮点型并归一化 (Z轴)
            z = depth_image.astype(np.float32) / depth_scale

            # 过滤无效点 (深度为0的点)，创建一个布尔掩码
            # 注意：如果保留所有点，传输带宽会很大，通常过滤掉无效点
            valid_mask = z > 0
            
            # 利用掩码提取有效点的 Z, U, V
            z_valid = z[valid_mask]
            u_valid = self.u_map[valid_mask]
            v_valid = self.v_map[valid_mask]

            # 批量计算 X 和 Y
            x_valid = (u_valid - cx) * z_valid / fx
            y_valid = (v_valid - cy) * z_valid / fy

            # 堆叠数据：现在是一个 (N, 3) 的大数组
            # points_data 形状类似 [[x1, y1, z1], [x2, y2, z2], ...]
            points_data = np.stack((x_valid, y_valid, z_valid), axis=-1)
            # =================================================================

            # 4. 创建 PointCloud2 消息
            # 虽然 point_cloud2.create_cloud 内部还有一点点循环，但比之前快得多
            header = depth_msg.header
            fields = [
                PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
                PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
                PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
            ]
            
            # 注意：points_data 必须转回列表或保持结构化，这步在大数据量下仍有耗时，
            # 但相比之前的计算耗时已经忽略不计。
            point_cloud_msg = point_cloud2.create_cloud(header, fields, points_data)

            self.publisher.publish(point_cloud_msg)
            
            # 改为 debug 级别，避免刷屏拖慢终端
            self.get_logger().debug(f'Published cloud with {len(z_valid)} points.')

        except Exception as e:
            self.get_logger().error(f'Error: {e}')
            import traceback
            self.get_logger().error(traceback.format_exc())

def main(args=None):
    rclpy.init(args=args)
    node = DepthToPointCloudNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()