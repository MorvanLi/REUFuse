# -*- coding: utf-8 -*-
# @File    : commom.py

# @Software: PyCharm
import os

_log_path = None
import datetime

def set_log_path(path):
    global _log_path
    _log_path = path

global_log_filename = f"log_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"

def log(obj, filename=global_log_filename):
    print(obj)

    if _log_path is not None:
        with open(os.path.join(_log_path, filename), 'a') as f:
            print(obj, file=f)


def mkdir(path):
    folder = os.path.exists(path)

    if not folder:  # 判断是否存在文件夹如果不存在则创建为文件夹
        os.makedirs(path)  # makedirs 创建文件时如果路径不存在会创建这个路径
        print("---  new folder...  ---")
        print("---  " + path + "  ---")
    else:
        print("---  There is " + path + " !  ---")