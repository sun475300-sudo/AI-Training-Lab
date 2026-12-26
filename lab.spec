# build.bat이 쓰는 PyInstaller 설정. 창용(AI Training Lab.exe)과 명령용(lab.exe)이 _internal 폴더를 함께 쓴다.
import glob
import os
import sysconfig

site = sysconfig.get_paths()["purelib"]
nvidia = os.path.join(site, "nvidia") + os.sep

a = Analysis(["main.py"], datas=[("data/hangul.npz", "data")], excludes=["cuda", "nvidia", "pytest", "tkinter"])

# CUDA용 PyTorch의 DLL은 nvidia 패키지에 흩어져 있다. torch/lib에 모으면 PyTorch가 추가 설정 없이 찾는다.
# CPU용 PyTorch로 묶으면 nvidia 폴더가 없으므로 아무것도 더하지 않는다.
a.binaries = [b for b in a.binaries if not os.path.normcase(b[1]).startswith(os.path.normcase(nvidia))]
a.binaries += [(os.path.join("torch", "lib", os.path.basename(p)), p, "BINARY")
               for p in glob.glob(nvidia + "**/*.dll", recursive=True)]

pyz = PYZ(a.pure)
# cuda-pathfinder를 뺐으므로 항상 나오는 안내다. 위에서 DLL을 모아 두어 동작에는 영향이 없다.
quiet = [("W ignore:cuda-pathfinder", None, "OPTION")]
window = EXE(pyz, a.scripts, quiet, exclude_binaries=True, name="AI Training Lab", console=False)
command = EXE(pyz, a.scripts, quiet, exclude_binaries=True, name="lab", console=True)
COLLECT(window, command, a.binaries, a.datas, name="AI-Training-Lab")
