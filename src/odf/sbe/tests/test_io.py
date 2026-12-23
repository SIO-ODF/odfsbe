from importlib.resources import path  # this was undeprecated in python 3.13

import xarray as xr

import odf.sbe.accessors  # noqa: F401
import odf.sbe.io as odf_io
import odf.sbe.tests.data as test_data
import odf.sbe.tests.data.BH25_18 as bh25_18_data
import odf.sbe.tests.data.HLY0904 as hly_data


def test_out():
    with path(test_data, "00101.nc") as fi:
        ds = xr.load_dataset(fi)
    with path(test_data, "00101.hex") as fi:
        expected = fi.read_bytes()

    assert ds.sbe.to_hex() == expected


def test_read_hex_mixed_line_ends(tmp_path):
    with path(bh25_18_data, "Station 1A.hex") as fi:
        ds = odf_io.read_hex(fi)

    # In the initial implementation, this would raise because the output did not match the input file hash
    ds.sbe.all_to_dir(tmp_path)

    assert "hdr" in ds
    assert "bl" in ds
    assert "hex" in ds
    assert "xmlcon" in ds
    assert "hex_errors" not in ds

    assert (tmp_path / "Station 1A.bl").exists()
    assert (tmp_path / "Station 1A.hdr").exists()
    assert (tmp_path / "Station 1A.hex").exists()
    assert (tmp_path / "STATION 1A.XMLCON").exists()


def test_read_hex_older(tmp_path):
    with path(hly_data, "047.hex") as fi:
        ds = odf_io.read_hex(fi)

    assert "nav" in ds
    assert "con" in ds
    assert "xmlcon" not in ds
    assert "mrk" not in ds

    ds.sbe.all_to_dir(tmp_path)

    assert (tmp_path / "047.bl").exists()
    assert (tmp_path / "047.CON").exists()
    assert (tmp_path / "047.hdr").exists()
    assert (tmp_path / "047.hex").exists()
    assert (tmp_path / "047.NAV").exists()


def test_read_hex(tmp_path):
    # Create test files
    hex_content = """* Test header\nnumber of bytes per scan = 2\r\n0102\r\n0304"""
    xmlcon_content = "<xml>Test XMLCON</xml>"
    bl_content = "Test BL content"  #   mrk-like
    hdr_content = "Test HDR content"
    mrk_content = "Test MRK content"  #   bl-like

    # Define file paths
    hex_path = tmp_path / "test_file.hex"
    xmlcon_path = tmp_path / "test_file.xmlcon"
    bl_path = tmp_path / "test_file.bl"
    hdr_path = tmp_path / "test_file.hdr"
    mrk_path = tmp_path / "test_file.mrk"

    # Write files to the tmp_path and run
    hex_path.write_text(hex_content)
    xmlcon_path.write_text(xmlcon_content)
    bl_path.write_text(bl_content)
    hdr_path.write_text(hdr_content)
    mrk_path.write_text(mrk_content)
    dataset = odf_io.read_hex(hex_path)

    # Check contents
    assert isinstance(dataset, xr.Dataset)
    assert "hex" in dataset
    assert "xmlcon" in dataset
    assert "bl" in dataset
    assert "hdr" in dataset
    assert "mrk" in dataset

    # Confirm it's what we put in
    assert dataset["xmlcon"].values.item() == xmlcon_content
    assert dataset["bl"].values.item() == bl_content
    assert dataset["hdr"].values.item() == hdr_content
    assert dataset["mrk"].values.item() == mrk_content

    # Test with a missing non-.hex file
    hdr_path.unlink()  # Remove the .hdr file
    dataset = odf_io.read_hex(hex_path)
    assert "hdr" not in dataset
