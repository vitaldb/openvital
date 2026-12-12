import openvital as arr
import numpy as np
import math

cfg = {
    'name': 'ECG - Heart Rate Variability',
    'group': 'Medical algorithms',
    'desc': 'Calculate Heart Rate Variability. Approximately 60-second data is required for calculating HF component and 120-second for LF. To calculate VLF, a longer signal is needed.',
    'reference': 'Heart rate variability. Standards of measurement, physiological interpretation, and clinical use. European Heart Journal (1996)17,354-381',
    'overlap': 2,  # 2 sec overlap for HR=30
    'interval': 300,  # 5 min
    'inputs': [{'name': 'ECG', 'type': 'wav'}],
    'outputs': [
        {'name': 'SDNN', 'type': 'num', 'unit': 'ms', 'min': 0, 'max': 100},
        {'name': 'RMSSD', 'type': 'num', 'unit': 'ms', 'min': 0, 'max': 10},
        {'name': 'pNN50', 'type': 'num', 'unit': '%', 'min': 0, 'max': 5},
        {'name': 'NNI', 'type': 'num', 'unit': 'ms', 'min': 500, 'max': 2500},
        {'name': 'TP', 'type': 'num', 'unit': 'ms2', 'min': 0, 'max': 200000},
        {'name': 'VLF', 'type': 'num', 'unit': 'ms2', 'min': 0, 'max': 200000},
        {'name': 'LF', 'type': 'num', 'unit': 'ms2', 'min': 0, 'max': 10000},
        {'name': 'HF', 'type': 'num', 'unit': 'ms2', 'min': 0, 'max': 10000},
        {'name': 'LF_HF', 'type': 'num', 'unit': '', 'min': 0, 'max': 100}
        ]
}


def run(inp, opt, cfg):
    trk_name = [k for k in inp][0]

    if 'srate' not in inp[trk_name]:
        return

    data = arr.interp_undefined(inp[trk_name]['vals'])
    srate = inp[trk_name]['srate']

    rlist = arr.detect_qrs(data, srate)  # detect r-peaks

    # import matplotlib.pyplot as plt
    # plt.figure(figsize=(50,30))
    # plt.plot(data, label='y')
    # for ann in rlist:
    #     plt.plot(ann, data[ann], 'ro')
    # plt.show()
    # plt.legend()
    # plt.savefig(f'mit-bih_img/{fileid}.png', bbox_inches='tight')
    # plt.close()

    # remove qrs before and after overlap, and those too close to either end
    # for the 200-ms template below (one such beat made the whole call fail)
    qrs_width = int(0.1 * srate)
    new_rlist = []
    for ridx in rlist:
        if cfg['overlap'] <= ridx / srate and qrs_width <= ridx <= len(data) - qrs_width:
            new_rlist.append(ridx)
    rlist = new_rlist
    if len(rlist) < 2:
        return

    ret_rpeak = [{'dt': ridx / srate, 'val': 1} for ridx in rlist]

    # average qrs
    qrslist = []
    for ridx in rlist:
        qrslist.append(data[ridx - qrs_width: ridx + qrs_width])
    avg_qrs = np.mean(np.array(qrslist), axis=0)

    # correlation coefficient
    celist = []
    for qrs in qrslist:
        ce = arr.corr(qrs, avg_qrs)
        celist.append(ce)

    # rr interval (ms)
    rri_list = np.diff(rlist) / srate * 1000

    nni_list = []  # nn interval (ms)
    ret_nni = []
    for i in range(len(rlist) - 1):
        if celist[i] < 0.9 or celist[i+1] < 0.9:
            continue

        # median RR interval nearest 10 beats
        med_rri = np.median(rri_list[max(0, i-5): min(len(rri_list), i+5)])

        rri = rri_list[i]

        if med_rri * 0.5 <= rri <= med_rri * 1.5:
            nni_list.append(rri)
            ret_nni.append({'dt': rlist[i+1] / srate, 'val': rri})

    vlf = 0  # 0.0033-0.04 Hz
    lf = 0  # 0.04-0.15 Hz
    hf = 0  # 0.15-0.4 Hz
    has_spectrum = len(ret_nni) >= 2
    if has_spectrum:
        # make time domain nni_data function by linear interpolation (200 hz)
        nni_srate = 200
        nni_data = [np.nan] * int(math.ceil(len(data) / srate * nni_srate))
        for nni in ret_nni:
            nni_data[int(nni['dt'] * nni_srate)] = nni['val']
        nni_data = arr.interp_undefined(nni_data)

        # The spectrum is that of the variation around the mean interval. Without removing
        # the mean, the window spread the (huge) power of the mean itself into the VLF band:
        # a perfectly regular 800-ms rhythm gave VLF = 67,713 ms2 instead of 0.
        nni_data = nni_data - np.mean(nni_data)

        # hamming window
        win = np.hamming(len(nni_data))
        nni_data = nni_data * win

        # Power spectral density (ms2/Hz), one-sided. Dividing by fs * sum(win^2) makes up for
        # the power the window takes away (dividing by fs * N gave 0.397 of the true power),
        # so that the sum over all frequencies times the bin width is the variance.
        psd = 2 * abs(np.fft.fft(nni_data)) ** 2 / (nni_srate * np.sum(win ** 2))
        for k in range(len(nni_data)):
            f = k * nni_srate / len(nni_data)
            if f < 0.0033:
                pass
            elif f < 0.04:
                vlf += psd[k]
            elif f < 0.15:
                lf += psd[k]
            elif f < 0.4:
                hf += psd[k]
            else:
                break

        # multiply the width (hz) to get the area under curve
        vlf *= nni_srate / len(nni_data)
        lf *= nni_srate / len(nni_data)
        hf *= nni_srate / len(nni_data)
    tp = vlf + lf + hf

    # lf_arrnorm = 0
    # hf_arrnorm = 0
    # if tp - vlf:
    #     lf_arrnorm = lf / (tp-vlf)
    #     hf_arrnorm = hf / (tp-vlf)

    lf_hf = 0
    if hf:
        lf_hf = lf / hf

    sdnn = np.std(nni_list) if len(nni_list) else 0

    dnni_list = abs(np.diff(nni_list))  # Difference between adjacent nn intervals
    nn50 = 0
    ret_dnni = []
    for i in range(len(dnni_list)):
        dnni = dnni_list[i]
        if dnni > 50:
            nn50 += 1
        ret_dnni.append({'dt': ret_nni[i+1]['dt'], 'val': dnni})

    if len(dnni_list) > 0:
        pnn50 = nn50 * 100 / len(dnni_list)
    else:
        pnn50 = 0

    rmssdnni = 0
    if len(dnni_list) > 0:
        for dnni in dnni_list:
            rmssdnni += dnni * dnni
        rmssdnni = (rmssdnni / len(dnni_list)) ** 0.5

    dt_last = cfg['interval']
    spec = (lambda v: [{'dt': dt_last, 'val': v}]) if has_spectrum else (lambda v: [])
    return [
        [{'dt': dt_last, 'val': sdnn}] if len(nni_list) else [],
        [{'dt': dt_last, 'val': rmssdnni}] if len(dnni_list) else [],
        [{'dt': dt_last, 'val': pnn50}] if len(dnni_list) else [],
        ret_nni,
        spec(tp),
        spec(vlf),
        spec(lf),
        spec(hf),
        spec(lf_hf) if hf else []
        ]
