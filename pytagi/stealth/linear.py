import cutagi_stealth

from pytagi.stealth.module import Layer
from pytagi.stealth.moments import Moments, MomentsDelta


class Linear(Layer):
    """Fully-connected layer, z = x W^T + b.

    weight has shape (output_size, input_size), bias (output_size,), as in
    torch.nn.Linear.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = True,
        gain_weight: float = 1.0,
        gain_bias: float = 1.0,
        init_method: str = "He",
    ):
        """
        Args:
            gain_weight: Scales the prior standard deviation of the weights.
                It does not change their initial means.
            gain_bias: The same for the bias.
            init_method: "He" or "Xavier".
        """
        self._has_bias = bias
        self._cpp_backend = cutagi_stealth.Linear(
            input_size, output_size, bias, gain_weight, gain_bias, init_method
        )

    @property
    def weight(self) -> Moments:
        return Moments(*self._cpp_backend.get_param("weight"))

    @weight.setter
    def weight(self, value: Moments):
        self._cpp_backend.set_param("weight", value.mu, value.var)

    @property
    def bias(self) -> Moments | None:
        if not self._has_bias:
            return None
        return Moments(*self._cpp_backend.get_param("bias"))

    @bias.setter
    def bias(self, value: Moments):
        self._cpp_backend.set_param("bias", value.mu, value.var)

    @property
    def weight_delta(self) -> MomentsDelta:
        """Delta of the weight from the last backward pass."""
        return MomentsDelta(*self._cpp_backend.get_param_delta("weight"))

    @property
    def bias_delta(self) -> MomentsDelta | None:
        """Delta of the bias from the last backward pass."""
        if not self._has_bias:
            return None
        return MomentsDelta(*self._cpp_backend.get_param_delta("bias"))
