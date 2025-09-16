#!/usr/bin/env python3

from json import dumps, load
import numpy
import os
from sys import argv, exit

from common.dataset import Dataset
from common import testing


def run_single_test(data_dir, output_dir):
    from estimate_trajectory import estimate_trajectory
    estimate_trajectory(data_dir, output_dir)


def check_test(data_dir):
    output_dir = os.path.join(data_dir, 'output')
    gt_dir = os.path.join(data_dir, 'gt')

    result_file = Dataset.get_testing_result_file(output_dir)
    testing.test_result(output_dir, gt_dir, result_file)

    result = Dataset.read_dict_of_lists(result_file, key_type=str)
    inliers = float(result['inliers'])
    translation_error = float(result['absolute.translation.mean'])
    rotation_error = float(result['relative.rotation.mean'])

    res = f'Ok, {inliers:.2f} {translation_error:.2f} {rotation_error:.2f}'
    return res


def eval(data_path):
    results = load(open(os.path.join(data_path, 'results.json')))
    if len(results) == 0:
        res = {'description': 'No datasets'}
    else:
        all_ok = True
        worst_translation = 0.0
        worst_rotation = 0.0
        worst_inliers = 1.0
        for result in results:
            status = result['status']
            if not status.startswith('Ok'):
                all_ok = False
                res = {'description': '', 'mark': 0}
                break

            inliers, translation_error, rotation_error = \
                [float(v) for v in status[4:].split()]

            if inliers < testing.INLIERS_THRESHOLD:
                all_ok = False
                res = {'description': f'Too few inliers ({inliers})'}
                break

            worst_translation = max(worst_translation, translation_error)
            worst_rotation = max(worst_rotation, rotation_error)
            worst_inliers = min(worst_inliers, inliers)

        if all_ok:
            res = {'description': f'tr {worst_translation:.2f} rot {worst_rotation:.2f} inl {worst_inliers:.2f}'}
    return res


if __name__ == '__main__':
    if len(argv) != 2:
        print(f'Usage: {argv[0]} tests_dir')
        exit(0)

    from glob import glob
    from json import dump
    from re import sub
    from time import time
    from traceback import format_exc
    from os import makedirs
    from os.path import basename, exists, join
    from shutil import copytree

    tests_dir = argv[1]

    results = []
    for input_dir in sorted(glob(join(tests_dir, '[0-9][0-9]_*_input'))):
        output_dir = sub('input$', 'check', input_dir)
        run_output_dir = join(output_dir, 'output')
        makedirs(run_output_dir, exist_ok=True)
        gt_src = sub('input$', 'gt', input_dir)
        gt_dst = join(output_dir, 'gt')
        if not exists(gt_dst):
            copytree(gt_src, gt_dst)

        try:
            start = time()
            run_single_test(input_dir, run_output_dir)
            end = time()
            running_time = end - start
        except:
            status = 'Runtime error'
            traceback = format_exc()
        else:
            try:
                status = check_test(output_dir)
            except:
                status = 'Checker error'
                traceback = format_exc()

        test_num = basename(input_dir)[:2]
        if status == 'Runtime error' or status == 'Checker error':
            print(test_num, status, '\n', traceback)
            results.append({'status': status})
        else:
            print(test_num, f'{running_time:.2f}s', status)
            results.append({
                'time': running_time,
                'status': status})

    # dump(results, open(join(tests_dir, 'results.json'), 'w'))
    res = eval(tests_dir)
    print(res['description'])
