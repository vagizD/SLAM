import pickle
import os
import pandas as pd

from common.dataset import Dataset

def read(path):
    with open(path, 'rb') as fhandle:
        obj = pickle.load(fhandle)
    return obj

def save(obj, path):
    with open(path, 'wb') as fhandle:
        pickle.dump(obj, fhandle)

def get_data(data_dir):
    rgb_list = Dataset.get_rgb_list_file(data_dir)
    images   = pd.read_csv(rgb_list, names=['#frame_id', 'img_path'], sep=' ').to_dict(orient='list')
    images  = dict(zip(images['#frame_id'], images['img_path']))
    images  = {k: os.path.join(data_dir, v) for k, v in images.items()}

    poses_path = Dataset.get_known_poses_file(data_dir)
    poses      = pd.read_csv(poses_path, sep=' ', index_col='#frame_id')

    intrinsics_path = Dataset.get_intrinsics_file(data_dir)
    intrinsics      = pd.read_csv(intrinsics_path, sep=' ').iloc[0, :].values[:-1]

    return images, poses, intrinsics
