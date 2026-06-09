# rfheatmap
A high-performance RF Heatmap implementation in pure Go

Inspired by the original heatmap.py and the rust/cargo plotsweep
app, the goal is to create .png RF visualizations of the CSV 
output produced by tools like rtl_power and hackrf_sweep within
the confines of a Raspberry Pi Zero / Zero 2W system. Rust is 
somewhat difficult to cross-compile to linux/arm64 from amd64 
operating systems and python is far too slow on low-end hardware.
