# odf.sbe
[![Tests CI Status](https://github.com/SIO-ODF/odfsbe/actions/workflows/run-tests.yml/badge.svg)](https://github.com/SIO-ODF/odfsbe/actions/workflows/run-tests.yml)
[![Doc Build Status](https://github.com/SIO-ODF/odfsbe/actions/workflows/build-docs.yml/badge.svg)](https://sio-odf.github.io/odfsbe/)
[![Coverage Status](https://coveralls.io/repos/github/SIO-ODF/odfsbe/badge.svg?branch=master)](https://coveralls.io/github/SIO-ODF/odfsbe?branch=master)

Read raw SeaBird CTD files (`.hex`, `.xmlcon`, `.bl`, `.hdr`, ...) into xarray, convert them to engineering units, and write them back out byte for byte.

## Install

```bash
pip install odf.sbe
```

## Quick start

```python
from odf.sbe import read_hex
import odf.sbe.accessors  # registers the ds.sbe accessor

ds = read_hex("00101.hex")  # finds the .xmlcon, .bl and .hdr next to it
data = ds.sbe.serialize()  # adds frequencies, voltages, position, etc.
```

** Documentation, examples and API reference: https://sio-odf.github.io/odfsbe/**

## License

BSD 3-Clause. See [LICENSE.md](https://github.com/SIO-ODF/odfsbe/blob/master/LICENSE.md).
