#!/bin/bash

export AWS_FPGA_REPO_DIR="$HOME/src/project_data/aws-fpga"
source /opt/Xilinx/2025.2/Vitis/settings64.sh
cd "$AWS_FPGA_REPO_DIR"
source ./vitis_setup.sh
source /opt/xilinx/xrt/setup.sh
export PLATFORM=/opt/Xilinx/2025.2/Vitis/platforms/xilinx_aws-vu47p-f2_202420_2.xpfm
cd ~/src/project_data/aws-fpga/vitis/examples/Vitis_Accel_Examples/.
