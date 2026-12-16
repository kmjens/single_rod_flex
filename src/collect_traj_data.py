import signac
import argparse
import freud
import hoomd
import json
import matplotlib
import os
import signac

import gsd
import gsd.hoomd
import gsd.pygsd

import numpy as np
import matplotlib.pyplot as plt

from utility import *
from matplotlib.lines import Line2D
from scipy.spatial import ConvexHull
from scipy.stats import linregress

# Sim -> experimental unit conversions (same values as BuoyancyAndGravity in utility.py)
MASS_CONV   = 7.863e-14       # kg per sim mass unit (approx mass of one rod)
LEN_CONV    = 3e-6            # m per sim length unit (3 um, approx rod width)
ENERGY_CONV = 2.0709735e-20   # J per sim energy unit (5 kT)
TIME_CONV   = LEN_CONV * np.sqrt(MASS_CONV / ENERGY_CONV)   # s per sim time unit (~0.005846)
LEN_CONV_UM = LEN_CONV * 1e6  # um per sim length unit
STEPS_PER_FRAME = 10000       # GSD write period (timesteps per frame)

# Keys that angle_analysis.py adds to extracted_timestep_data.npz
ANGLE_KEYS = ['rod_axis', 'mesh_normals', 'closest_mesh_indices', 'angle_deg',
              'angle_mu', 'angle_sigma', 'angle_n_neighbors']

def GUV_shape_analysis(mesh_positions, mesh_com):
    """Shape of the GUV mesh in one frame.

    mesh_positions : (n_mesh, 3) unwrapped vertex positions
    mesh_com       : (3,) mean of mesh_positions

    Returns a dict (sim units):
      mesh_len_ratio_xy_z : a / c, where
                              a = distance in the xy-plane from the COM to the farthest vertex
                              c = half the mesh height, (z_max - z_min) / 2
                            1 = as wide as tall, > 1 = flattened onto the substrate
      eccentricity        : sqrt(1 - c^2/a^2); 0 = sphere. NaN if taller than wide (c > a)
      sphericity          : pi^(1/3) (6V)^(2/3) / A; 1 = sphere, < 1 = deformed.
                            V and A are from the convex hull of the vertices, so no
                            ellipsoid is assumed, but inward dents are not seen.
      hull_volume, hull_area
      shape_tensor        : (3, 3) gyration tensor S_ij = < dr_i dr_j > over vertices
      shape_eigvals       : (3,) eigenvalues of S, ascending (l1 <= l2 <= l3)
      radius_of_gyration  : sqrt(l1 + l2 + l3)
      asphericity         : l3 - (l1 + l2)/2
      acylindricity       : l2 - l1
      shape_anisotropy    : relative shape anisotropy kappa^2; 0 = sphere, 1 = line
    """
    pos = np.asarray(mesh_positions, dtype=np.float64)
    dr = pos - np.asarray(mesh_com, dtype=np.float64)

    # Semi-axes. Height uses z_max - z_min, not z_max alone, because z = 0 is the
    # starting center of the GUV and not its bottom.
    a = np.sqrt(np.max(dr[:, 0]**2 + dr[:, 1]**2))
    c = (pos[:, 2].max() - pos[:, 2].min()) / 2

    mesh_len_ratio_xy_z = a / c
    eccentricity = np.sqrt(1 - (c / a)**2) if c <= a else np.nan

    # Sphericity
    hull = ConvexHull(pos)
    sphericity = np.pi**(1/3) * (6 * hull.volume)**(2/3) / hull.area

    # Shape (gyration) tensor
    S = dr.T @ dr / len(dr)
    l1, l2, l3 = np.linalg.eigvalsh(S)
    Rg2 = l1 + l2 + l3
    asphericity = l3 - (l1 + l2) / 2
    acylindricity = l2 - l1

    return {
        'mesh_len_ratio_xy_z': mesh_len_ratio_xy_z,
        'eccentricity': eccentricity,
        'sphericity': sphericity,
        'hull_volume': hull.volume,
        'hull_area': hull.area,
        'shape_tensor': S,
        'shape_eigvals': np.array([l1, l2, l3]),
        'radius_of_gyration': np.sqrt(Rg2),
        'asphericity': asphericity,
        'acylindricity': acylindricity,
        'shape_anisotropy': (asphericity**2 + 0.75 * acylindricity**2) / Rg2**2,
    }

def load_previous_angles(npz_file, mesh_com_positions):
    """Angle results that angle_analysis.py added to an existing npz file.

    CollectData rewrites that file, which would delete them. They are kept only
    if the trajectory is unchanged.
    """
    if not os.path.exists(npz_file):
        return {}
    with np.load(npz_file) as old:
        if 'angle_deg' not in old.files:
            return {}
        if not np.array_equal(old['mesh_com_positions'], mesh_com_positions):
            print("Trajectory changed: old angle results dropped, re-run AngleAnalysis.")
            return {}
        return {k: old[k] for k in ANGLE_KEYS if k in old.files}

def compute_msd_crg(mesh_com, active_com):
    """Mesh-COM MSD and rod-GUV displacement coupling C_RG for every frame lag.

    For lag k (k >= 1), using all time origins:
        dG = mesh_com[k:] - mesh_com[:-k]
        dR = active_com[k:] - active_com[:-k]
        MSD(k)  = < |dG|^2 >
        C_RG(k) = sum(dG . dR) / sqrt( sum|dG|^2 * sum|dR|^2 )
    Lag 0 is left as NaN, matching the notebook.
    """
    # float64 so small displacements are not lost to float32 rounding
    G = np.asarray(mesh_com, dtype=np.float64)
    R = np.asarray(active_com, dtype=np.float64)
    n_frames = len(G)

    msd = np.full(n_frames, np.nan)
    crg = np.full(n_frames, np.nan)
    n_pairs = np.zeros(n_frames, dtype=np.int64)

    for lag in range(1, n_frames):
        dG = G[lag:] - G[:-lag]
        dR = R[lag:] - R[:-lag]
        sum_GG = np.sum(dG * dG)
        sum_RR = np.sum(dR * dR)

        n_pairs[lag] = len(dG)
        msd[lag] = sum_GG / len(dG)
        den = np.sqrt(sum_GG * sum_RR)
        if den > 0:
            crg[lag] = np.sum(dG * dR) / den

    return msd, crg, n_pairs

def CollectData_implementation(job, communicator):
    #############################################
    ## Unit Conversions
    #############################################
    SP = JobParser(job)

    f = gsd.pygsd.GSDFile(open(job.fn('Run.gsd'), 'rb'))
    traj = gsd.hoomd.HOOMDTrajectory(f)

    if len(traj) == 0:
        raise RuntimeError(f"Run.gsd has no frames for job {job.id}: it stopped before any were written.")

    time_indices = np.arange(len(traj))

    timesteps = time_indices * STEPS_PER_FRAME           # timesteps since the first saved frame
    time_exp = timesteps * SP.dt * TIME_CONV             # seconds
    L = np.float32(LEN_CONV_UM)                          # um per sim length
    V = np.float32(LEN_CONV_UM / TIME_CONV)              # (um/s) per (sim length / sim time)

    # all positions of every particle over time
    all_mesh_positions = []
    all_active_positions = []
    all_const_positions = []

    # positions of coms over time
    mesh_com_positions   = []
    mesh_com_velocities  = []
    active_com_positions = []
    active_orientations  = []
    active_com_velocities = []

    sim_timesteps = []      # HOOMD timestep of each frame (includes equilibration)
    shape_per_frame = []    # one GUV_shape_analysis dict per frame

    for frame in traj:

        sim_timesteps.append(frame.configuration.step)

        positions = frame.particles.position
        velocities = frame.particles.velocity
        typeids = frame.particles.typeid
        orientations = frame.particles.orientation
        images = frame.particles.image

        # Box dimensions
        box = frame.configuration.box
        Lx = box[0]
        Ly = box[1]
        Lz = box[2]

        # Unwrap all particle positions
        unwrapped_positions = positions + images * np.array([Lx, Ly, Lz])

        # Mesh particles
        mask = (typeids == 0)
        mesh_positions = unwrapped_positions[mask]
        mesh_com = np.average(mesh_positions, axis=0)
        
        all_mesh_positions.append(mesh_positions)
        mesh_com_positions.append(mesh_com)

        mesh_velocities = velocities[mask]
        mesh_com_velocities.append(np.average(mesh_velocities, axis=0))


        # Active rods
        mask = (typeids == 1)
        active_positions = unwrapped_positions[mask]
        all_active_positions.append(active_positions)
        active_com_positions.append(np.average(active_positions, axis=0)) #works for multiple rods
        active_velocities = velocities[mask]
        active_com_velocities.append(np.average(active_velocities, axis=0))

        active_orientations.append(orientations[mask]) #only works for 1 active rod right now


        # Rod constituents
        mask = (typeids == 2)
        const_positions = unwrapped_positions[mask]
        all_const_positions.append(const_positions)
        

        ## Shape analysis:
        shape_per_frame.append(GUV_shape_analysis(mesh_positions, mesh_com))

    print("Positions taken successfully from GSD.")

    # Convert remaining lists to NumPy arrays
    all_mesh_positions = np.asarray(all_mesh_positions, dtype=np.float32)
    all_active_positions = np.asarray(all_active_positions, dtype=np.float32)
    all_const_positions = np.asarray(all_const_positions, dtype=np.float32)

    all_const_positions = np.asarray(all_const_positions, dtype=np.float32)

    mesh_com_positions = np.asarray(mesh_com_positions, dtype=np.float32)
    mesh_com_velocities = np.asarray(mesh_com_velocities, dtype=np.float32)

    active_com_positions = np.asarray(active_com_positions, dtype=np.float32)
    active_orientations = np.asarray(active_orientations, dtype=np.float32)
    active_com_velocities = np.asarray(active_com_velocities, dtype=np.float32)

    # {name: array with one entry per frame}
    sim_timesteps = np.asarray(sim_timesteps, dtype=np.int64)
    shape = {key: np.array([s[key] for s in shape_per_frame]) for key in shape_per_frame[0]}

    #############################################
    ## Displacements
    #############################################
    # COM displacement from the first frame
    mesh_com_displacements   = mesh_com_positions - mesh_com_positions[0]
    active_com_displacements = active_com_positions - active_com_positions[0]
    # rod COM relative to mesh COM (rod position in the GUV frame)
    active_rel_mesh_positions = active_com_positions - mesh_com_positions

    #############################################
    ## MSD and C_RG
    #############################################
    msd, crg, n_pairs = compute_msd_crg(mesh_com_positions, active_com_positions)

    lag_frames = np.arange(len(timesteps))
    lag_time = timesteps - timesteps[0]                  # lag in simulation timesteps
    lag_time_exp = lag_time * SP.dt * TIME_CONV          # lag in seconds

    
    #############################################
    ## Save in one compressed file
    # Sim units: lengths in sim length, velocities in sim length / sim time, time in timesteps.
    # *_exp: lengths in um, velocities in um/s, time in s, MSD in um^2. C_RG is dimensionless.
    #############################################
    
    output_file = job.fn('extracted_timestep_data.npz')
    previous_angles = load_previous_angles(output_file, mesh_com_positions)

    np.savez_compressed(
        output_file,
        # time
        timesteps=timesteps,
        sim_timesteps=sim_timesteps,
        time_exp=time_exp,

        # per-particle positions
        all_mesh_positions=all_mesh_positions,
        all_active_positions=all_active_positions,
        all_const_positions=all_const_positions,
        all_mesh_positions_exp=all_mesh_positions * L,
        all_active_positions_exp=all_active_positions * L,
        all_const_positions_exp=all_const_positions * L,

        # COM positions
        mesh_com_positions=mesh_com_positions,
        active_com_positions=active_com_positions,
        active_rel_mesh_positions=active_rel_mesh_positions,
        mesh_com_positions_exp=mesh_com_positions * L,
        active_com_positions_exp=active_com_positions * L,
        active_rel_mesh_positions_exp=active_rel_mesh_positions * L,

        # COM displacements from frame 0
        mesh_com_displacements=mesh_com_displacements,
        active_com_displacements=active_com_displacements,
        mesh_com_displacements_exp=mesh_com_displacements * L,
        active_com_displacements_exp=active_com_displacements * L,

        # COM velocities
        mesh_com_velocities=mesh_com_velocities,
        active_com_velocities=active_com_velocities,
        mesh_com_velocities_exp=mesh_com_velocities * V,
        active_com_velocities_exp=active_com_velocities * V,

        # orientation (unitless quaternions)
        active_orientations=active_orientations,

        # MSD and C_RG vs lag (index = lag in frames; lag 0 is NaN)
        lag_frames=lag_frames,
        lag_time=lag_time,
        lag_time_exp=lag_time_exp,
        MSD=msd,
        MSD_exp=msd * LEN_CONV_UM**2,
        CRG=crg,
        n_pairs=n_pairs,

        # conversion factors used
        len_conv_um=LEN_CONV_UM,
        time_conv_s=TIME_CONV,
        dt=SP.dt,
        steps_per_frame=STEPS_PER_FRAME,

        # kept from an earlier AngleAnalysis, if there was one
        **previous_angles,
    )

    # GUV shape per frame, in its own small file (the one above holds every vertex).
    # Sim units: multiply lengths by len_conv_um, shape_tensor and shape_eigvals by len_conv_um**2.
    shape_file = job.fn('mesh_shape_data.npz')
    np.savez_compressed(
        shape_file,
        sim_timesteps=sim_timesteps,
        time_exp=time_exp,
        len_conv_um=LEN_CONV_UM,
        **shape,
    )

    print(f"Extracted data (timesteps, MSD, C_RG, exp units) saved to: {output_file}")
    print(f"GUV shape data saved to: {shape_file}")

def CollectData(*jobs):
    processes_per_directory = os.environ['ACTION_PROCESSES_PER_DIRECTORY']
    communicator = hoomd.communicator.Communicator()
    CollectData_implementation(jobs[communicator.partition], communicator)
    

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--action', required=True)
    parser.add_argument('directories', nargs='+')
    args = parser.parse_args()

    project = signac.get_project()
    jobs = [project.open_job(id=directory) for directory in args.directories]
    globals()[args.action](*jobs)
