import openvital as arr
import numpy as np

cfg = {
    'name': 'PLETH - Pulse Transit Time',
    'group': 'Medical algorithms',
    'desc': 'Calculate pulse transit time.',
    'reference': '',
    'overlap': 5,
    'interval': 30,
    'inputs': [{'name': 'ECG', 'type': 'wav'}, {'name': 'PLETH', 'type': 'wav'}],
    'outputs': [
        {'name': 'PTT_MIN', 'type': 'num', 'unit': 'ms', 'min': 100, 'max': 500},
        {'name': 'PTT_DMAX', 'type': 'num', 'unit': 'ms', 'min': 100, 'max': 500},
        {'name': 'PTT_MAX', 'type': 'num', 'unit': 'ms', 'min': 100, 'max': 500},
        {'name': 'R_PEAK', 'type': 'num', 'min': 0, 'max': 2}
        ]
    }


def run(inp, opt, cfg):
    trk_names = [k for k in inp]
    
    if 'srate' not in inp[trk_names[0]] or 'srate' not in inp[trk_names[1]]:
        return
    if len(inp[trk_names[0]]['vals']) == 0 or len(inp[trk_names[1]]['vals']) == 0:
        return  # a window without one of the waves (it raised in band_pass)

    ecg_data = arr.interp_undefined(inp[trk_names[0]]['vals'])
    ecg_srate = inp[trk_names[0]]['srate']

    pleth_data = arr.interp_undefined(inp[trk_names[1]]['vals'])
    pleth_srate = inp[trk_names[1]]['srate']
    pleth_data = arr.band_pass(pleth_data, pleth_srate, 0.5, 15)

    ecg_rlist = arr.detect_qrs(ecg_data, ecg_srate)
    pleth_minlist, pleth_maxlist = arr.detect_peaks(pleth_data, pleth_srate)

    dpleth = np.diff(pleth_data)
    pleth_dmaxlist = [] # index of the maximum slope between peak and nadir in pleth
    for i in range(len(pleth_minlist)):  # maxlist is one less than minlist
        dmax_idx = arr.max_idx(dpleth, pleth_minlist[i], pleth_maxlist[i+1])
        pleth_dmaxlist.append(dmax_idx)

    pttmax_list = []
    pttmin_list = []
    pttdmax_list = []
    for i in range(len(ecg_rlist) - 1):
        if len(pleth_minlist) == 0:
            continue
        if len(pleth_maxlist) == 0:
            continue

        rpeak_dt = ecg_rlist[i] / ecg_srate
        rpeak_dt_next = ecg_rlist[i+1] / ecg_srate
        if rpeak_dt < cfg['overlap']:
            continue

        # the pulse of this beat: the first foot (min) in pleth after this R peak
        # and before the next one, with the steepest upstroke and the peak that follow it.
        # pleth_minlist[k] < pleth_dmaxlist[k] < pleth_maxlist[k+1] belong to one pulse.
        found = -1
        for k, minidx in enumerate(pleth_minlist):
            if minidx > rpeak_dt * pleth_srate:
                if minidx <= rpeak_dt_next * pleth_srate:
                    found = k
                break
        if found < 0:  # no pulse for this beat (it used to take the pulse of a later beat)
            continue
        found_minidx = pleth_minlist[found]
        found_dmaxidx = pleth_dmaxlist[found]
        found_maxidx = pleth_maxlist[found + 1]

        max_dt = found_maxidx / pleth_srate
        if max_dt > cfg['interval']:
            continue
        min_dt = found_minidx / pleth_srate
        dmax_dt = found_dmaxidx / pleth_srate

        pttmax_list.append({'dt': max_dt, 'val': (max_dt - rpeak_dt) * 1000})
        pttdmax_list.append({'dt': dmax_dt, 'val': (dmax_dt - rpeak_dt) * 1000})
        pttmin_list.append({'dt': min_dt, 'val': (min_dt - rpeak_dt) * 1000})

    # in the order of cfg['outputs'] (R_PEAK and PTT_MAX were returned swapped)
    return [
        pttmin_list,
        pttdmax_list,
        pttmax_list,
        [{'dt': idx / ecg_srate, 'val': 1} for idx in ecg_rlist if idx / ecg_srate >= cfg['overlap']]]  # the overlap's were given before
