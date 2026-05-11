"""检查相机信息的格式"""
import pickle
import numpy as np

with open('/workspace/data/ada_track_infos_train.pkl', 'rb') as f:
    data = pickle.load(f)

info = data['infos'][0]
cam_info = info['cams']['CAM_FRONT']

print("sensor2lidar_rotation type:", type(cam_info['sensor2lidar_rotation']))
print("sensor2lidar_rotation:", cam_info['sensor2lidar_rotation'])
if isinstance(cam_info['sensor2lidar_rotation'], (list, np.ndarray)):
    arr = np.array(cam_info['sensor2lidar_rotation'])
    print("sensor2lidar_rotation shape:", arr.shape)
    print("sensor2lidar_rotation array:\n", arr)

print("\nsensor2lidar_translation type:", type(cam_info['sensor2lidar_translation']))
print("sensor2lidar_translation:", cam_info['sensor2lidar_translation'])
if isinstance(cam_info['sensor2lidar_translation'], (list, np.ndarray)):
    arr = np.array(cam_info['sensor2lidar_translation'])
    print("sensor2lidar_translation shape:", arr.shape)





