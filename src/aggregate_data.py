"""Collect every analyzed simulation into one table, one row per job.

The per-job calculations are done by row (action CollectData). This script is not
a row action. Run it once, from the project directory, when those have finished:
    python ../../src/aggregate_data.py

Only jobs that have both CollectData npz files are included. The rest are listed.

Writes simulation_summary.csv in the project directory. Fill in `motion_type`
(and `notes`) there by hand. If you run the script again after more jobs finish,
those two columns, and any other column you add yourself, are kept.
"""
import argparse
import os

import numpy as np
import pandas as pd
import signac

OUTPUT_NAME = 'simulation_summary.csv'
MANUAL_COLUMNS = ['motion_type', 'notes']
NPZ_FILES = ['extracted_timestep_data.npz', 'mesh_shape_data.npz']

STEPS_PER_FRAME = 10000   # GSD write period
LAG_S = 5.0               # lag time (s) for C_RG and MSD, as in the SI

# Per-frame quantities in mesh_shape_data.npz, saved as time mean and std
SHAPE_KEYS = ['mesh_len_ratio_xy_z', 'eccentricity', 'sphericity', 'hull_volume',
              'hull_area', 'radius_of_gyration', 'asphericity', 'acylindricity',
              'shape_anisotropy']


def shape_results(job):
    """Time averages of the per-frame GUV shape."""
    results = {}
    with np.load(job.fn('mesh_shape_data.npz')) as data:
        for key in SHAPE_KEYS:
            values = data[key]
            values = values[np.isfinite(values)]
            results[f'{key}_mean'] = values.mean() if len(values) else np.nan
            results[f'{key}_std'] = values.std() if len(values) else np.nan
        # eccentricity is undefined in frames where the GUV is taller than wide
        results['frac_frames_taller_than_wide'] = np.mean(np.isnan(data['eccentricity']))
        results['n_frames'] = len(data['sim_timesteps'])
        return results, int(data['sim_timesteps'][-1])


def motion_results(job):
    """C_RG and MSD at LAG_S, and the rod angle if AngleAnalysis has been run."""
    results = {}
    with np.load(job.fn('extracted_timestep_data.npz')) as data:
        lag_time = data['lag_time_exp']
        if lag_time[-1] >= LAG_S:
            i = np.argmin(np.abs(lag_time - LAG_S))
            results[f'CRG_{LAG_S:g}s'] = data['CRG'][i]
            results[f'MSD_{LAG_S:g}s_um2'] = data['MSD_exp'][i]
        if 'angle_mu' in data.files:
            results['angle_mean_deg'] = float(data['angle_mu'])
            results['angle_std_deg'] = float(data['angle_sigma'])
    return results


def job_row(job):
    """One table row: statepoint, how far the run got, and the results."""
    shape, last_timestep = shape_results(job)
    row = {'jobid': job.id, **dict(job.statepoint())}
    # HOOMD timestep of the last analyzed frame. runtime is the absolute timestep
    # at which project.py stops, so the two can be compared directly.
    row['last_timestep'] = last_timestep
    row['ended_early'] = last_timestep < row['runtime'] - STEPS_PER_FRAME
    row.update(shape)
    row.update(motion_results(job))
    return row


def keep_manual_columns(df, output_file, drop_missing):
    """Copy hand-entered columns from the existing table, matched on jobid."""
    for col in MANUAL_COLUMNS:
        df[col] = ''
    if not os.path.exists(output_file):
        return df

    # Read as plain text so labels come back exactly as typed
    old = pd.read_csv(output_file, dtype=str, keep_default_na=False, encoding='utf-8-sig')
    old = old[old['jobid'] != '']
    if old['jobid'].duplicated().any():
        raise SystemExit(f"{output_file} lists a jobid twice. Fix that first; nothing was changed.")
    old = old.set_index('jobid')
    manual = [c for c in old.columns if c in MANUAL_COLUMNS or c not in df.columns]

    labelled = old.index[(old[manual] != '').any(axis=1)]
    lost = [jobid for jobid in labelled if jobid not in set(df['jobid'])]
    if lost and not drop_missing:
        raise SystemExit(f"{len(lost)} jobs with hand-entered values are not among the analyzed jobs "
                         f"(first: {lost[0]}). Nothing was changed. "
                         "Use --drop-missing to remove them.")

    for col in manual:
        df[col] = df['jobid'].map(old[col]).fillna('')
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--drop-missing', action='store_true',
                        help='drop labelled jobs that are not among the analyzed jobs')
    args = parser.parse_args()

    project = signac.get_project()
    output_file = os.path.join(project.path, OUTPUT_NAME)

    rows, skipped = [], []
    for job in project:
        missing = [f for f in NPZ_FILES if not job.isfile(f)]
        if missing:
            skipped.append(f"{job.id}  missing {', '.join(missing)}")
        else:
            rows.append(job_row(job))
    if not rows:
        raise SystemExit('No jobs have both npz files yet. Run CollectData with row first.')
    df = pd.DataFrame(rows)
    df = keep_manual_columns(df, output_file, args.drop_missing)

    # Columns to look at while labelling go first
    first = ['jobid', *[c for c in df.columns if c in MANUAL_COLUMNS],
             'aspect_rat', 'length_rat', 'k_bend', 'fA', 'num_flattener',
             'last_timestep', 'runtime', 'ended_early']
    first = [c for c in first if c in df.columns]
    df = df[first + [c for c in df.columns if c not in first]]
    df = df.sort_values([c for c in ['num_flattener', 'k_bend', 'fA', 'aspect_rat', 'length_rat']
                         if c in df.columns])

    # Write to a temp file first so a crash can't destroy the labels
    df.to_csv(output_file + '.tmp', index=False)
    os.replace(output_file + '.tmp', output_file)

    print(f"{len(df)} jobs saved to {output_file}")
    print(f"  ended early:           {df['ended_early'].sum()}")
    print(f"  without a motion_type: {(df['motion_type'] == '').sum()}")
    if skipped:
        print(f"{len(skipped)} jobs not included:")
        print('  ' + '\n  '.join(skipped))


if __name__ == '__main__':
    main()
