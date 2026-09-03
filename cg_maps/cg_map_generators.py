from channels.channel import Channel
from channels.tomographic_channel import TomographicChannel
from common.environment import UrbanEnvironmentGenerator


class ChannelParameters():

    def __init__(
        self,
        freq_carrier,
        bandwidth,
        tx_dbpower: float,
        noise_dbpower,
        min_link_capacity=None,
    ):
        """ 
        Initializes the channel parameters.
        Args:
        - `freq_carrier`: carrier frequency in Hz.
        - `bandwidth`: bandwidth in Hz.
        - `tx_dbpower`: transmit power in dBW.
        - `noise_dbpower`: noise power in dBW.
        - `min_link_capacity`: minimum link capacity in bits/s.
        """
        self.freq_carrier = freq_carrier
        self.bandwidth = bandwidth
        self.tx_dbpower = tx_dbpower
        self.noise_dbpower = noise_dbpower
        self.min_link_capacity = min_link_capacity


class CgMapGenerator():

    def generate(self) -> Channel:
        raise NotImplementedError(
            "This method should be overridden by subclasses.")


class TomographicCgMapGenerator(CgMapGenerator):

    def __init__(self, environment_generator: UrbanEnvironmentGenerator,
                 channel_params: ChannelParameters):
        """ Args:
        - `environment_generator` is a generator object that creates
          `UrbanEnvironment` instances (e.g. `UrbanEnvironmentGenerator`).
        - `channel_params` is an object of class ChannelParameters that contains
            the parameters of the channel.
        """
        self.environment_generator = environment_generator
        self.channel_params = channel_params

    def generate(self) -> TomographicChannel:
        """Generates a TomographicChannel object with a random environment."""

        env = self.environment_generator.generate()

        return TomographicChannel(
            slf=env.slf,
            freq_carrier=self.channel_params.freq_carrier,
            bandwidth=self.channel_params.bandwidth,
            tx_dbpower=self.channel_params.tx_dbpower,
            noise_dbpower=self.channel_params.noise_dbpower,
        )
