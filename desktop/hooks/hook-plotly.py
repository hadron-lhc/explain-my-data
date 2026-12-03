from PyInstaller.utils.hooks import collect_data_files

datas = collect_data_files("plotly", includes=["package_data/plotly.min.js"])
