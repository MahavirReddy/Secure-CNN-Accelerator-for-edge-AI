#!/usr/bin/env python3
"""Exact integer reference for the Kaggle-trained MNIST .mem model used by the RTL."""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
MN = ROOT / "Source_Code/MNIST/Design_Files"
CONV1_SHIFT, CONV2_SHIFT, DENSE1_SHIFT = 15, 7, 6

def read_i8(path):
    raw = np.fromiter((int(s, 16) for s in path.read_text().split()), dtype=np.int64)
    return np.where(raw >= 128, raw - 256, raw).astype(np.int64)

def read_i32(path):
    raw = np.fromiter((int(s, 16) for s in path.read_text().split()), dtype=np.uint64)
    signed = np.where(raw >= (1 << 31), raw.astype(object) - (1 << 32), raw.astype(object))
    return np.asarray(signed, dtype=np.int64)

def read_u8(path):
    return np.fromiter((int(s, 16) for s in path.read_text().split()), dtype=np.uint8)

def pool2_unsigned(x):
    c, h, w = x.shape
    out = np.empty((c, h // 2, w // 2), dtype=np.uint8)
    for y in range(h // 2):
        for xx in range(w // 2):
            out[:, y, xx] = np.maximum.reduce((x[:, 2*y, 2*xx], x[:, 2*y, 2*xx+1], x[:, 2*y+1, 2*xx], x[:, 2*y+1, 2*xx+1]))
    return out

def activate(acc, shift):
    # floor division matches signed SystemVerilog arithmetic right shift.
    return np.clip(np.floor_divide(acc, 1 << shift), 0, 127).astype(np.uint8)

def main():
    image = read_u8(MN / 'Conv2D_1/mnist_conv1_image.hex').reshape(1, 28, 28)
    w1 = read_i8(MN / 'Conv2D_1/mnist_conv1_weights.mem').reshape(32, 1, 3, 3)[:, 0]
    b1 = read_i32(MN / 'Conv2D_1/mnist_conv1_bias.mem')
    win1 = np.lib.stride_tricks.sliding_window_view(image[0], (3, 3))
    acc1 = np.einsum('yxij,oij->oyx', win1.astype(np.int64), w1, dtype=np.int64, optimize=True)
    c1 = activate(acc1 + b1[:, None, None], CONV1_SHIFT)
    p1 = pool2_unsigned(c1)

    w2 = read_i8(MN / 'Conv2D_2/mnist_conv2_weights.mem').reshape(64, 32, 3, 3)
    b2 = read_i32(MN / 'Conv2D_2/mnist_conv2_bias.mem')
    win2 = np.lib.stride_tricks.sliding_window_view(p1.astype(np.int64), (3, 3), axis=(1, 2))
    acc2 = np.einsum('cyxij,ocij->oyx', win2, w2, dtype=np.int64, optimize=True)
    c2 = activate(acc2 + b2[:, None, None], CONV2_SHIFT)
    p2 = pool2_unsigned(c2)

    dense1 = np.concatenate([read_i8(MN / f'Dense_1/dense1_weights_block{i}.mem').reshape(128, 200) for i in range(8)], axis=1)
    b3 = read_i32(MN / 'Dense_1/mnist_dense1_bias.mem')
    feat = p2.reshape(-1).astype(np.int64)
    h_acc = dense1 @ feat + b3
    h = activate(h_acc, DENSE1_SHIFT).astype(np.int64)

    w4 = read_i8(MN / 'Dense_2/mnist_dense2_weights.mem').reshape(10, 128)
    b4 = read_i32(MN / 'Dense_2/mnist_dense2_bias.mem')
    logits = w4 @ h + b4
    print('Python fixed-point reference output scores:')
    for digit, score in enumerate(logits):
        print(f'  {digit}: {int(score)}')
    print(f'Python predicted digit: {int(np.argmax(logits))}')
    print(f'Layer shifts: conv1={CONV1_SHIFT}, conv2={CONV2_SHIFT}, dense1={DENSE1_SHIFT}')
    print(f'Feature shapes: conv1={c1.shape}, pool1={p1.shape}, conv2={c2.shape}, pool2={p2.shape}')
    print('First 16 conv1 activations:', c1.reshape(-1)[:16].tolist())
    print('First 16 pool1 activations:', p1.reshape(-1)[:16].tolist())
    print('First 16 conv2 activations:', c2.transpose(1, 2, 0).reshape(-1)[:16].tolist())
    print('First 16 pool2 activations:', feat[:16].tolist())
    print('First 16 dense1 activations:', h[:16].tolist())

if __name__ == '__main__':
    main()
