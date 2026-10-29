"""
Install the PrePro Auto Python SDK (editable):

    cd sdk
    pip install -e .

Then:
    from prepro_auto_client import PreProAuto
"""

from setuptools import setup, find_packages

setup(
    name="prepro-auto-client",
    version="0.1.0",
    description="Python SDK for the PrePro Auto dataset preprocessing API",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[],  # uses only the standard library (urllib)
)
