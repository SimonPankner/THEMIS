import time 
import os 
import numpy as np 
from PIL import Image 
from pycoral.adapters import classify 
from pycoral.adapters import common 
from pycoral.utils.dataset import read_label_file 
from pycoral.utils.edgetpu import make_interpreter 
from periphery import GPIO 
from mnist_data import load_mnist 
import sys 
import random 

def main(): 
    parser = argparse.ArgumentParser( formatter_class=argparse.ArgumentDefaultsHelpFormatter) 
    parser.add_argument( '-m', '--model', required=True, help='File path of .tflite file.') 
    parser.add_argument( '-d', '--dataset', required=True, type=int, help='Dataset to be used.')
    parser.add_argument( '-r', '--random', help='random image', default=0) 
    parser.add_argument( '-k', '--top_k', type=int, default=1, help='Max number of classification results') 
    parser.add_argument( '-t', '--threshold', type=float, default=0.0, help='Classification score threshold') 
    parser.add_argument( '-c', '--count', type=int, default=1, help='Number of times to run inference') 
    parser.add_argument( '-f', '--firstindex', type=int, default=0, help='first index')
    args = parser.parse_args()
    
    interpreter = make_interpreter(*args.model.split('@')) 
    interpreter.allocate_tensors() 
    # Model must be uint8 quantized 
    if common.input_details(interpreter, 'dtype') != np.uint8: 
        raise ValueError('Only support uint8 input type.') 
    size = common.input_size(interpreter) 
    
    #init trigger pin 
    trigger = GPIO("/dev/gpiochip0", 39, "out") 
    trigger.write(False) 
    
    # load datasets
    x_train = np.load("datasets_trojan_densenet/clean_imgs_train.npy") 
    x_test = np.load("datasets_trojan_densenet/clean_imgs_test.npy") 
    y_train = np.load("datasets_trojan_densenet/y_train.npy") 
    y_test = np.load("datasets_trojan_densenet/y_test.npy") 
    adv_train_all = np.load("datasets_trojan_densenet/poisoned_imgs_train.npy") 
    adv_test_all = np.load("datasets_trojan_densenet/poisoned_imgs_test.npy") 
    
    index = args.firstindex 
    dset_no = args.dataset 
    
    if dset_no == 0: 
        images = x_train 
        labels = y_train 
    elif dset_no == 1: 
        images = x_test 
        labels = y_test 
    elif dset_no == 2: 
        images = adv_train_all 
        labels = y_train 
    elif dset_no == 3: 
        images = adv_test_all 
        labels = y_test 
    print(images.shape) 
    print(labels.shape) 
    
    params = common.input_details(interpreter, 'quantization_parameters') 
    
    # execute once for loading model on TPU
    img = images[0] 
    input_img = np.uint8(img/params["scales"] + params["zero_points"]) 
    common.set_input(interpreter, input_img) 
    interpreter.invoke() 
    
    correct = 0 
    print(params["scales"]) 
    print(params["zero_points"]) 
    for c in range(args.count): 
        if args.random == "1": 
            cur_idx = random.randint(0,images.shape[0]-1) 
        else: 
            cur_idx = index+c 
        start = time.perf_counter() 
        input_img = images[cur_idx] 
        common.set_input(interpreter, input_img) 
        
        trigger.write(True) 
        interpreter.invoke() 
        trigger.write(False) 
        
        inference_time = time.perf_counter() - start time.sleep(0.005) 
        classes = classify.get_classes(interpreter, args.top_k, args.threshold) 
        
        print('%.1fms' % (inference_time * 1000)) 
        print('-------RESULTS--------') 
        print(f'resulting label: {classes[0][0]}') 
        print(f'target label: {labels[cur_idx]}') 
        
        if labels[cur_idx] == classes[0][0]: 
            print("Correct prediction") 
            correct += 1 
        else: 
            print("Incorrect prediction")
            
            
if __name__ == '__main__': 
    main()
