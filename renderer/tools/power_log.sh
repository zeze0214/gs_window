#!/usr/bin/env bash
# Logs the board's supply every 0.2 s to a file that survives a reset (each line is synced to disk). Run it next to
# a test that might take the board down; after a reset the end of the log tells a power brown-out (the voltages sag
# before the log stops) from a crash (they stay steady to the last line).
#   ./power_log.sh [file] &            default ~/gs_window/power.log;  stop with kill %1
# Columns: unix time, vph_pwr (system rail) mV, usb_in mV, usb_in current (raw ADC), DP status, SoC temperature m°C
out=${1:-$HOME/gs_window/power.log}
adc=$(dirname "$(grep -l . /sys/bus/iio/devices/iio:device*/in_voltage_vph_pwr_input 2>/dev/null | head -1)")
[ -r "$adc/in_voltage_vph_pwr_input" ] || { echo "error: no PMIC ADC with vph_pwr found"; exit 1; }
echo "# $(date '+%F %T') boot $(cut -c1-8 /proc/sys/kernel/random/boot_id): time vph_mV usbin_mV usbin_i_raw dp temp_mC" >> "$out"
while :; do
    read -r v < "$adc/in_voltage_vph_pwr_input"
    read -r u < "$adc/in_voltage_usb_in_v_div_16_input"
    read -r i < "$adc/in_voltage_usb_in_i_uv_input"
    read -r s < /sys/class/drm/card0-DP-1/status
    read -r t < /sys/class/thermal/thermal_zone0/temp
    printf '%s %d %d %d %s %d\n' "$EPOCHREALTIME" $((v / 1000)) $((u / 1000)) "$i" "$s" "$t" >> "$out"
    sync "$out"
    sleep 0.2
done
