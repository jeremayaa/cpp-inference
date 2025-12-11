import numpy as np


def conv1d_same_single_in(x, w, b):
    """
    1D convolution with 1 input channel, multiple output channels.

    x : np.array, shape [T]
    w : np.array, shape [C_out, K]
    b : np.array, shape [C_out]

    returns: y, shape [C_out, T]
    """
    x = x.astype(np.float32)
    C_out, K = w.shape
    T = x.shape[0]
    pad = K // 2

    y = np.zeros((C_out, T), dtype=np.float32)

    for c in range(C_out):
        for t in range(T):
            acc = b[c]
            for k in range(K):
                idx = t + k - pad  # "same" padding
                if 0 <= idx < T:
                    acc += w[c, k] * x[idx]
            y[c, t] = acc
    return y


def conv1d_same_multi_in(x, w, b):
    """
    1D convolution with multiple input channels, 1 output channel.

    x : np.array, shape [C_in, T]
    w : np.array, shape [C_in, K]
    b : float scalar

    returns: y, shape [T]
    """
    x = x.astype(np.float32)
    C_in, T = x.shape
    Cw, K = w.shape
    assert Cw == C_in
    pad = K // 2

    y = np.zeros(T, dtype=np.float32)

    for t in range(T):
        acc = float(b)
        for c in range(C_in):
            for k in range(K):
                idx = t + k - pad
                if 0 <= idx < T:
                    acc += w[c, k] * x[c, idx]
        y[t] = acc
    return y


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def keep_segment_centers(mask):
    """
    Compress contiguous True segments into a single True at the center index.
    mask : 1D boolean array, shape [T]
    returns: new_mask : 1D boolean array, shape [T]
    """
    mask = np.asarray(mask, dtype=bool)
    T = mask.shape[0]

    new_mask = np.zeros(T, dtype=bool)

    i = 0
    while i < T:
        if not mask[i]:
            i += 1
            continue

        # start of a True segment
        start = i
        while i < T and mask[i]:
            i += 1
        end = i - 1  # inclusive

        center = (start + end) // 2
        new_mask[center] = True

    return new_mask


def qrs_detector(signal, w1, b1, w2, b2, prob_threshold=0.5):
    """
    returns:
        prob        : [T] float
        mask_raw    : [T] bool (prob >= threshold, wide blobs)
        mask_center : [T] bool (one True per positive segment)
    """
    C_hidden, _, K1 = w1.shape
    _, C_hidden2, K2 = w2.shape
    assert C_hidden == C_hidden2

    w1_2d = w1[:, 0, :]        # [C_hidden, K1]
    w2_2d = w2[0, :, :]        # [C_hidden, K2]
    b1_1d = b1                 # [C_hidden]
    b2_scalar = float(b2[0])   # scalar

    # 1st conv + ReLU
    h = conv1d_same_single_in(signal, w1_2d, b1_1d)   # [C_hidden, T]
    h = np.maximum(h, 0.0)

    # 2nd conv + sigmoid
    z = conv1d_same_multi_in(h, w2_2d, b2_scalar)     # [T]
    prob = sigmoid(z)

    mask_raw = prob >= prob_threshold
    mask_center = keep_segment_centers(mask_raw)

    return prob, mask_raw, mask_center
