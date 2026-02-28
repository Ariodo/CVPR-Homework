import numpy as np
import struct
from array import array

class MnistDataloader():
    def __init__(self, train_img_path, train_label_path, test_img_path, test_label_path):
        self.train_img_path = train_img_path
        self.train_label_path = train_label_path
        self.test_img_path = test_img_path
        self.test_label_path =  test_label_path
    
    def read_image_label(self, img_filepath, label_filepath):
        # 读取标签
        with open(label_filepath, 'rb') as f:
            magic, size = struct.unpack(">II", f.read(8))
            labels = np.frombuffer(f.read(), dtype=np.uint8)

        # 读取图像
        with open(img_filepath, 'rb') as f:
            magic, size, rows, cols = struct.unpack(">IIII", f.read(16))
            # 直接将剩下的数据读入 numpy array
            img_data = np.frombuffer(f.read(), dtype=np.uint8)
            # 重新整理形状：(图片数量, 高, 宽)
            images = img_data.reshape(size, rows, cols)

        return images, labels

    def load_data(self):
        x_train, y_train = self.read_image_label(self.train_img_path,self.train_label_path)
        x_test, y_test = self.read_image_label(self.test_img_path,self.test_label_path)
        return (x_train, y_train), (x_test, y_test)




