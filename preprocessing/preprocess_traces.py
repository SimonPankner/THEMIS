import numpy as np
import torch
from tqdm import tqdm
import gzip
from multiprocessing import Pool
from sklearn.decomposition import IncrementalPCA
import pickle
import torchvision.transforms as transforms
import os
import re
from preprocess_filters import normalize_trace, butter_bandpass_filter, butter_highpass_filter, butter_lowpass_filter
from scipy.signal import ShortTimeFFT
from scipy.signal.windows import hann
from kymatio.torch import Scattering1D
from pathlib import Path
from scipy.signal import find_peaks

MODE_NAME = "test_adv"
DSET_NO = 3
INPUT_DIR = f"gtsrb_traces_bn/gtsrb_trace_{DSET_NO}"
DIR_NAME = "preprocessed_traces_bn"

NUM_PROCESSES = 50
NUM_TRACES = 500
SEQUENCES = 100
PEAK_PROMINENCE = 20
SAMPLING_F = 1000000000

def min_max_normalize(x):
    max_val = np.max(x)
    min_val = np.min(x)
    res = (x - min_val) / (max_val - min_val)
    return res

def align_and_filter_segments(ref_point, segments):
    res_segments = []
    errs = 0
    aligned = None
    first_error = 0
    for i in range(segments.shape[0]):
        s = segments[i]
        filtered = butter_bandpass_filter(s, 245000000, 255000000, SAMPLING_F)
        peaks = find_peaks(filtered, prominence=PEAK_PROMINENCE)
        peaks = peaks[0]
        try:
            p = peaks[0]
        except IndexError:
            #print(i)
            errs += 1
            if aligned is not None:
                res_segments.append(aligned)
            else:
                first_error += 1
            continue
        aligned = np.zeros(shape=(s.shape[0]))
        if p > ref_point:
            diff = p - ref_point
            al_trace = s[diff:]
            aligned[:(s.shape[0]-diff)] = al_trace
        elif p < ref_point:
            diff = ref_point - p
            al_trace = s[:-diff]
            aligned[diff:] = al_trace
        else:
            aligned = s
        res_segments.append(aligned)
        if first_error > 0:
            for j in range(first_error):
                res_segments.append(aligned)
            first_error = 0
    print(f"Errors: {errs}")
    return np.array(res_segments)


def create_wo_align(arg, train=True):
    idx, ref_point = arg
    f_no = idx
    if train:
        files = os.listdir(f"{INPUT_DIR}")
        pattern = re.compile(fr'dset_{DSET_NO}_{f_no}_{NUM_TRACES}_.*')
        files = [f for f in files if pattern.search(f)]
        if len(files) > 1:
            print(f'double: {files}')
        elif len(files) < 1:
            raise Exception(f"no match for pattern: {pattern}")
        fname = files[0]
    try:
        f = gzip.GzipFile(f"{INPUT_DIR}/{fname}", "r")
        trace_content = np.load(f)
    except Exception as e:
        print(f'Exception occured: {e}')
        return
    trace_content = np.array(trace_content, dtype=np.float64) 
    trace_content = trace_content[1946:(1946+50000200)]
    segments = np.array(np.split(trace_content, SEQUENCES))
    segments = align_and_filter_segments(ref_point, segments)
    mode = f'gtsrb_{MODE_NAME}'
    for i in range(segments.shape[0]):

        trc = segments[i,49000:480000]
        normalized = trc
        trc_tensor = torch.from_numpy(np.expand_dims(np.expand_dims(normalized, axis=0), axis=0))
        Path(f"{DIR_NAME}/{mode}").mkdir(parents=True, exist_ok=True)
        torch.save(trc_tensor, f"{DIR_NAME}/{mode}/trace_{(idx)*100+i}_{MODE_NAME}.pt")
    print(f'wrote traces {mode}/{idx*100}')

if __name__ == "__main__":
    ref_point = 50000
    pool = Pool(NUM_PROCESSES)
    indices = [(i, ref_point) for i in range(NUM_TRACES)]
    fnames = pool.map(create_wo_align, indices)
