Reconstruction Module
=====================

.. module:: snapy

Fifth-order WENO
----------------

Select WENO-Z with ``wenoz`` or Jiang–Shu WENO with ``weno5``. Both need
three ghost cells. For a shock problem, apply nonlinear reconstruction to
density, velocity, pressure and species in both directions.

.. code-block:: yaml

   dynamics:
     reconstruct:
       vertical:   {type: wenoz, shock: true}
       horizontal: {type: wenoz, shock: true}

With ``shock: false``, velocity and pressure use the fifth-order linear
scheme and density and species use the selected WENO weights. On uniform
CPU and CUDA grids, WENO-Z computes the two face states together. Stretched
x1 grids and cubed-sphere radial columns use the local finite-volume
coefficients for each face.

Classes
-------

ReconstructOptions
~~~~~~~~~~~~~~~~~~

.. class:: ReconstructOptions

   Reconstruction scheme configuration options.

   .. method:: interp() -> InterpOptions
               interp(value: InterpOptions) -> ReconstructOptions

      Get or set the interpolation options. For example, in Python use
      ``ReconstructOptions().interp(InterpOptions("wenoz")).shock(True)``.

   .. method:: shock() -> bool
               shock(value: bool) -> ReconstructOptions

      Apply the selected nonlinear scheme to velocity and pressure as well
      as density and species when enabled.
