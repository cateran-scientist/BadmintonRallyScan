"""把 TrackNetV3 的 TrackNet 模块导出为 ONNX 并转 OpenVINO IR"""
import sys, os
sys.path.insert(0, r'P:\tracknet\TrackNetV3-master')
import torch
from utils.general import get_model, HEIGHT, WIDTH

ckpt_path = r'P:\tracknet\ckpts_raw\ckpts\TrackNet_best.pt'
ckpt = torch.load(ckpt_path, map_location='cpu')
pd = ckpt['param_dict']
seq_len = pd['seq_len']
bg_mode = pd['bg_mode']
print('seq_len', seq_len, 'bg_mode', bg_mode)

model = get_model('TrackNet', seq_len, bg_mode).eval()
model.load_state_dict(ckpt['model'])

in_ch = (seq_len + 1) * 3 if bg_mode == 'concat' else seq_len * 3
dummy = torch.zeros(1, in_ch, HEIGHT, WIDTH)
onnx_path = r'P:\tracknet\tracknet.onnx'
torch.onnx.export(model, dummy, onnx_path, input_names=['input'], output_names=['heatmap'],
                  opset_version=13, dynamo=False)
print('onnx saved', round(os.path.getsize(onnx_path) / 1e6, 1), 'MB')

import openvino as ov
ov_model = ov.convert_model(onnx_path)
ov.save_model(ov_model, r'P:\tracknet\tracknet.xml')
print('IR saved')
