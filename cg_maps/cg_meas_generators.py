import h5py
import numpy as np

from cg_maps.cg_map_estimators.data_structures import CgMeas
from cg_maps.cg_map_estimators.measurement_collection import collect_cg_meas
from cg_maps.cg_map_generators import CgMapGenerator
from cg_maps.loc_pair_generators import LocPairGenerator

from common.grid import RectangularGrid3D


class CgMeasGenerator():

    def generate(self) -> CgMeas:
        raise NotImplementedError(
            "This method should be overridden by subclasses.")

    def augment(self, cg_meas: CgMeas) -> CgMeas:
        """Apply data augmentation (random transformation: rotation and mirroring) to the input CgMeas object."""

        def flip_across_x_axis(cg_meas):
            """ Flip across x-axis
                Args:
                    cg_meas: CgMeas object containing the measurements and locations.
                Returns:
                    cg_meas object
            """
            m_locs = cg_meas.m_locs
            m_locs_x_shift = m_locs.copy()
            m_locs_x_shift[:, [0, 3]] *= -1
            return CgMeas(m_locs=m_locs_x_shift, v_meas=cg_meas.v_meas)

        def flip_across_y_axis(cg_meas):
            """ Flip across y-axis
                Args:
                    cg_meas: CgMeas object containing the measurements and locations.                    
                Returns:
                    cg_meas object            
            """
            m_locs = cg_meas.m_locs
            # Flip across y-axis
            m_locs_y_shift = m_locs.copy()
            m_locs_y_shift[:, [1, 4]] *= -1
            return CgMeas(m_locs=m_locs_y_shift, v_meas=cg_meas.v_meas)

        def rotate_around_z_axis(cg_meas):
            """ Rotate the terminal locations by a random angle.
                Args:
                    cg_meas: CgMeas object containing the measurements and locations.                    
                Returns:
                    cg_meas object
            """
            angle_rad = np.random.uniform(-np.pi, np.pi)

            # Create the rotation matrix
            m_rotation = np.array([[np.cos(angle_rad),
                                    np.sin(angle_rad), 0],
                                   [-np.sin(angle_rad),
                                    np.cos(angle_rad), 0], [0, 0, 1]])
            # Apply the same rotation to both the tx and rx locations
            m_rotation_full = np.kron(np.eye(2), m_rotation)

            return CgMeas(m_locs=cg_meas.m_locs @ m_rotation_full,
                          v_meas=cg_meas.v_meas)

        flip_across_x = np.random.rand() < 0.5
        if flip_across_x:
            cg_meas = flip_across_x_axis(cg_meas)

        flip_across_y = np.random.rand() < 0.5
        if flip_across_y:
            cg_meas = flip_across_y_axis(cg_meas)

        cg_meas = rotate_around_z_axis(cg_meas)

        return cg_meas


class CgMeasGeneratorFromCgMapGenerator(CgMeasGenerator):
    # The constructor takes a CgMapGenerator (e.g. the tomographic one) and a
    # LocPairGenerator.
    #
    # The `generate` method generates a Channel using the CgMapGenerator, then
    #  generates measurement locations using the LocPairGenerator, and finally
    #  collects measurements via collect_cg_meas
    #
    """
    This class produces CgMeas objects by first generating a channel using a
    CgMapGenerator, and then obtaining measurements at locations specified by a
    LocPairGenerator or a np.ndarray.
    
    If `loc_spec` is a LocPairGenerator, then we will invoke its `generate`
    method to obtain the measurement locations. If `loc_spec` is a np.ndarray,
    then we will use these measurement locations directly without invoking any
    `generate` method. 
    """

    def __init__(self, map_gen: CgMapGenerator,
                 loc_spec: LocPairGenerator | np.ndarray):
        self.map_gen = map_gen
        self.loc_spec = loc_spec

    def generate(self):
        ch = self.map_gen.generate()
        if isinstance(self.loc_spec, LocPairGenerator):
            m_locs_pairs = self.loc_spec.generate()
        else:
            m_locs_pairs = self.loc_spec
        cg_meas = collect_cg_meas(ch, m_locs_pairs)
        return cg_meas


class RTCgMeasGenerator(CgMeasGenerator):
    prefix = "Ottawa_CoSite"

    def __init__(self,
                 processed_RT_cg_meas_output_path,
                 l_env_inds,
                 b_discard_negligible_meas: bool = True,
                 b_use_augmentation: bool = True,
                 min_num_meas: int | None = None):
        """
        
        Args:
            - `processed_RT_cg_meas_output_path`: Path to the HDF5 file containing the list of CgMeas objects and the radius.
            - `l_env_inds`: Only the environments with these indices will be
              used for generating measurements.
            - b_discard_negligible_meas: If True, discard the negligible meas (-np.inf) from the CgMeas.
            - b_use_augmentation: If True, apply data augmentation (random transformation: rotation and mirroring) to the generated CgMeas objects in the `generate` method.
            - min_num_meas: If not None, discard the environments with number of measurements less than this value.
        
        """

        # Read the .h5 file -> l_cg_meas -> keep only the entries of
        # l_cg_meas with indices in l_env_inds -> store the resulting list of
        # CgMeas in self.l_cg_meas
        #
        # Set self.radius to the radius in the pickle file

        d_l_cg_meas_and_radius = RTCgMeasGenerator._load_processed_rt_cg_meas_from_binary_data(
            processed_RT_cg_meas_output_path)
        self.l_cg_meas = [
            CgMeas.remove_negligible_meas(
                d_l_cg_meas_and_radius["l_cg_meas"][i])
            if b_discard_negligible_meas else
            d_l_cg_meas_and_radius["l_cg_meas"][i] for i in l_env_inds
        ]
        if min_num_meas is not None:
            self.l_cg_meas = [
                cg_meas for cg_meas in self.l_cg_meas
                if cg_meas.num_meas >= min_num_meas
            ]

        self.radius = d_l_cg_meas_and_radius["max_radius"]
        self.use_augmentation = b_use_augmentation

    @staticmethod
    def _load_processed_rt_cg_meas_from_binary_data(
            processed_RT_cg_meas_output_path: str):
        """
        Load the processed RT data from a binary file (HDF5 format) and return a dictionary containing the list of CgMeas objects and the maximum radius.
        Args:
            processed_RT_cg_meas_output_path (str): Path to the binary file containing the processed RT data.
        Returns:
            dict: A dictionary containing the list of CgMeas objects and the maximum radius.
                - "l_cg_meas": List of CgMeas objects, each containing unique pair of terminal locations and corresponding channel gain values.
                - "max_radius": Maximum radius of circles enclosing the tx and rx locations across environments.
        """

        with h5py.File(processed_RT_cg_meas_output_path, "r") as f:
            l_cg_meas = []
            for name in f["l_cg_meas"]:
                group = f["l_cg_meas"][name]
                m_locs = group["m_locs"][...]
                v_meas = group["v_meas"][...]
                l_cg_meas.append(CgMeas(m_locs=m_locs, v_meas=v_meas))
            return {"l_cg_meas": l_cg_meas, "max_radius": f["max_radius"][()]}

    def show_info(self):
        print(f"Number of environments: {len(self.l_cg_meas)}")
        print(
            f"Sorted number of measurements in each environment: {sorted([cg_meas.num_meas for cg_meas in self.l_cg_meas])}"
        )

    def set_grid(self, grid: RectangularGrid3D):
        self.grid = grid  # We will invoke this with a grid whose size is at least 2*self.radius in each dimension.

    def generate(self) -> CgMeas:
        #
        # Randomly select one of the CgMeas in self.l_cg_meas
        #
        # Apply data augmentation (random transformation: rotation and mirroring)
        #
        # Add self.grid.center to the tx and rx locations in the resulting CgMeas object
        #
        # Return the resulting CgMeas object

        cg_meas = np.random.choice(self.l_cg_meas)
        if self.use_augmentation:
            cg_meas = self.augment(cg_meas)
        return CgMeas(m_locs=cg_meas.m_locs + np.tile(self.grid.center, 2),
                      v_meas=cg_meas.v_meas)
