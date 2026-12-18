# rtl-loop P5: out-of-context synth + place + route of NPU.v alone at the
# platform clock (75 MHz -> 13.333 ns). Not the grading build; it predicts
# NPU timing and resources before a full `make prog`.
# Run from any directory (Vivado drops clockInfo.txt etc. into the cwd):
#   vivado -mode batch -nojournal -nolog -source <repo>/tests/ooc_npu.tcl -tclargs <outdir>
set out [lindex $argv 0]
file mkdir $out
set root [file normalize [file join [file dirname [info script]] ..]]
foreach f {NPU bert_vector bert_binary_lane bert_row_sum bert_scalar bert_softmax} {
    read_verilog $root/Platform/hw/srcs/$f.v
}
synth_design -top NPU -part xc7a100tcsg324-1 -mode out_of_context
create_clock -name clk -period 13.333 [get_ports clk]
report_utilization -file $out/util_synth.rpt
opt_design
place_design
route_design
report_timing_summary -max_paths 5 -file $out/timing.rpt
report_utilization -file $out/util_route.rpt
report_utilization -hierarchical -file $out/util_hier.rpt
set wns [get_property SLACK [get_timing_paths -max_paths 1 -setup]]
set whs [get_property SLACK [get_timing_paths -max_paths 1 -hold]]
# Worst path through the GEMM part (excluding the vector and scalar engines).
set nv [get_timing_paths -max_paths 1 -setup -through [get_cells -hier -filter {IS_SEQUENTIAL && NAME !~ "vector_engine*" && NAME !~ "scalar_engine*"}]]
puts "OOC_NONVEC WNS=[get_property SLACK $nv] [get_property STARTPOINT_PIN $nv] -> [get_property ENDPOINT_PIN $nv]"
puts "OOC_RESULT WNS=$wns WHS=$whs"
