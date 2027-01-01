"""Non-gravitational acceleration parameters."""

import quivr as qv


class NonGravParams(qv.Table):
    """Marsden-Sekanina non-gravitational acceleration parameters.

    ``model`` names the law g(r) that scales the accelerations with the
    distance r from the Sun:

    ``"inverse_square"``
        g(r) = 1/r^2 (Yarkovsky)
    ``"marsden_water"``
        water ice, with JPL's constants (alpha, r0, m, n, k) =
        (0.1112620426, 2.808, 2.15, 5.093, 4.6142). Constants set on the row
        are used in their place.
    ``"marsden"``
        the constants on the row; all five are required

    with

    .. code-block:: text

        g(r) = alpha * (r/r0)^{-m} * (1 + (r/r0)^n)^{-k}

    Every call that takes orbits reads the law the same way. A row that states
    only some of the five constants, a "marsden" row without them, and an
    "inverse_square" row whose constants are another law raise ``ValueError``.

    Solar radiation pressure is a separate, additive force slot; see
    :class:`~empyrean.orbits.srp.SRPParams` (``orbits.srp``). It is NOT a
    NonGravParams model; ``a1``/``a2``/``a3`` here are always radial /
    transverse / normal Marsden accelerations (au/day^2).
    """

    a1 = qv.Float64Column()  # radial (au/day^2)
    a2 = qv.Float64Column()  # transverse (au/day^2)
    a3 = qv.Float64Column()  # normal (au/day^2)
    model = qv.LargeStringColumn()

    # Marsden g(r) constants: all five or none
    alpha = qv.Float64Column(nullable=True)  # normalizing constant
    r0 = qv.Float64Column(nullable=True)  # reference distance (au)
    m = qv.Float64Column(nullable=True)  # power-law exponent
    n = qv.Float64Column(nullable=True)  # inner power-law exponent
    k = qv.Float64Column(nullable=True)  # outer damping exponent

    # Time delay for g(r) evaluation (days)
    dt = qv.Float64Column(nullable=True)  # outgassing peak offset from perihelion
