# Third-party notices

The [BSD 3-Clause License](LICENSE) applies to PLUTO Proto's original code. Third-party calibration data and atomic data retain their applicable upstream terms.

## Solar instrument colormaps

The AIA, EUI, and XRT colormaps follow the corresponding [SunPy](https://sunpy.org/) color-table conventions. SunPy's copyright notice and license terms are reproduced in [SUNPY_LICENSE.txt](SUNPY_LICENSE.txt).

## Solar instrument response tables

PLUTO Proto bundles the numerical response tables and original calibration metadata from Bifrost Proto 0.1.47. The tables were generated using SolarSoft (SSWIDL) routines and instrument calibration resources. Bifrost Proto converted the legacy IDL outputs for SDO/AIA and Hinode/XRT, and the HRI EUV FITS response and accompanying IDL data for Solar Orbiter/EUI, into the common NumPy format.

| Instrument | Calibration data recorded in the bundled metadata |
| --- | --- |
| SDO/AIA | Seven EUV channels from density- and temperature-dependent IDL tables using Asplund 2021 coronal abundances. |
| Hinode/XRT | Nine filters from density- and temperature-dependent IDL tables using Asplund 2021 coronal abundances. |
| Solar Orbiter/EUI | HRI EUV 174 Å FITS response using extended Feldman (1992) coronal abundances, with the original hydrogen-to-electron density conversion. |

Each channel's `metadata.json` records its source filename, checksum, abundances, ionization equilibrium where available, units, normalization, and out-of-range response. See the [instrument response resources](src/pluto_proto/resources/instrument_responses/) and [Bifrost Proto conversion tools](https://github.com/dnobrega/bifrost-proto/tree/a686c6f36edd347ff95345188493d65c26e4a8d7/tools/build_instrument_responses).

When publishing synthetic observables, credit the relevant instrument teams, calibration providers, SolarSoft contributors, and atomic-data authors, including CHIANTI where applicable.
