# Tool environment for this project. Source it:  source scripts/env.sh
# Sets paths only. It does not source aws-fpga/vitis_setup.sh, which uses sudo and can reinstall packages.
source /opt/Xilinx/2025.2/Vitis/settings64.sh
source /opt/xilinx/xrt/setup.sh > /dev/null
export PLATFORM=/opt/Xilinx/2025.2/Vitis/platforms/xilinx_aws-vu47p-f2_202420_2.xpfm
export PLAT=$PLATFORM
