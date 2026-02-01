"""Setup file for rltrading package."""

from setuptools import setup, find_packages

setup(
    name="rltrading",
    version="1.0.0",
    description="Production RL trading system",
    packages=find_packages(),
    install_requires=[
        "gymnasium>=0.29.0",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "pyyaml>=6.0",
        "stable-baselines3>=2.0.0",
        "yfinance>=0.2.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "scipy>=1.11.0",
    ],
    python_requires=">=3.9",
    entry_points={
        'console_scripts': [
            'rltrading-train=scripts.train:main',
            'rltrading-eval=scripts.evaluate:main',
        ],
    },
)
