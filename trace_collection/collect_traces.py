from pyvisa import ResourceManager, VisaIOError
import numpy as np
import gzip
import multiprocessing
import datetime
import time
import re
import subprocess
import serial
import pathlib

MEASUREMENT_CHANNEL = 2
ADDR_TCPIP = "TCPIP0::192.168.2.97::INSTR"
NB_MEASUREMENTS = 500
FILE_PATH_OUT = 'gtsrb_traces_bn/gtsrb_trace'
LABELS_OUT_PATH = 'gtsrb_traces_bn/res_labels_gtsrb'
OSC_TIMEOUT = 5000
BAUDRATE = 115200
DUT_PATH = '/dev/ttyACM0'
NO_SEQUENCES = 100
MODEL = "models/resnet18_gtsrb_quant_bn_edgetpu.tflite"

def open_scope():
    rm = ResourceManager()
    oscilloscope = rm.open_resource(ADDR_TCPIP)
    oscilloscope.clear()
    oscilloscope.timeout = OSC_TIMEOUT
    oscilloscope.write('COMM_HEADER OFF')
    return oscilloscope

def measure_scope(oscilloscope):
    oscilloscope.write('c{}:wf? dat2?'.format(MEASUREMENT_CHANNEL))
    data = oscilloscope.read_raw()
    raw_data = np.frombuffer(data, dtype=np.int8, offset=15)
    return raw_data
    
def setup_DUT():
    ser = serial.Serial(DUT_PATH, baudrate=BAUDRATE)
    ser.reset_input_buffer()
    ser.reset_output_buffer()
    ser.write(b'\r\n')
    ser.flush()
    logged_in = True

    line = b"" 
    while b"mendel@bored-umpire:~" not in line or  b" " not in line:
        line += ser.read()
        if b"Mendel GNU/Linux (eagle) bored-umpire ttyGS0" in line:
            logged_in = False
            break
        if b"Password: " in line or b"Login " in line:
            ser.write(b'\r\n')
            line = b""

    if not logged_in:
        print("## Logging in")
        line = b"" 
        while b"login: " not in line:
            line += ser.read()
        ser.write(b'mendel\r\n')
        line2 = b"" 
        while b"Password: " not in line2:
            line2 += ser.read()
        ser.write(b'mendel\r\n')

        line = b"" 
        while b"mendel@bored-umpire:~$ " not in line:
            line += ser.read()
        print("## Logged in")
    ser.write(b'cd ~/tpu\r\n')
    line = b""
    while b"mendel@bored-umpire:~/tpu$" not in line:
        line += ser.read()
    return ser

def start_on_DUT(ser, random, timestamp, dset_no, index=0):
    print("#######################")
    start_command = f"python3 gtsrb_trojans.py --model {MODEL} -r {random} -c {NO_SEQUENCES} --firstindex {index} -d {dset_no}".encode()
    ser.write(b"%b\r\n" % start_command)
    ser.flush()
    line = b""
    while not b"BATCH DONE" in line:
        line += ser.read()
        if b"ValueError: Failed to load delegate from libedgetpu.so" in line:
            time.sleep(300)
            start_command = f"python3 gtsrb_trojans.py --model {MODEL} -r {random} -c {NO_SEQUENCES} --firstindex {index} -d {dset_no}".encode()
            ser.write(b"%b\r\n" % start_command)
            ser.flush()
            line = b""
    res_msg = line.decode()
    label_arr = res_msg.split("resulting label: ")[1:]
    label_str = ""
    for l in label_arr:
        label_str += l[0] + ", "
    res = label_str[:-2]
    print(res)
    with open(f'{LABELS_OUT_PATH}_{dset_no}/labels_{timestamp}', 'a') as f:
        f.write(res + "\n")
    line = b""
    print(f"finished decryption {index//NO_SEQUENCES}, random = {random}")

def write_csv_file(data, filename):
    f = gzip.GzipFile(filename, "w")
    np.save(file=f, arr=data)
    f.close()

def write_data_to_file(data, filename, pool):
    pool.apply_async(write_csv_file, args = (data, filename))

def apply_postprocessing(data):
    return data


for j in range(4):
    pathlib.Path(f"{FILE_PATH_OUT}_{j}").mkdir(parents=True, exist_ok=True)
    pathlib.Path(f"{LABELS_OUT_PATH}_{j}").mkdir(parents=True, exist_ok=True)
ser = setup_DUT()
oscilloscope = open_scope()
random = 1
pool = multiprocessing.Pool(4)
timestamp = str(datetime.datetime.now()).replace(" ", "_").replace(":", "-")
mean = [None, None]
var = [None, None]
ns = [1, 1]
for d_set in range(0,4):
    for i in range(NB_MEASUREMENTS):
        start = time.time()
        r = 1
        out_dut = start_on_DUT(ser, str(r), timestamp, d_set)
        time.sleep(0.5)
        data = measure_scope(oscilloscope)
        fname = f'{FILE_PATH_OUT}_{d_set}/dset_{d_set}_{i}_{NB_MEASUREMENTS}_{timestamp}'
        print(fname)
        write_data_to_file(data, fname, pool)
        print(f'wrote {fname}')
        print(f'time: {time.time() - start}s')
time.sleep(100)
