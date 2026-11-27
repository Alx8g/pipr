#!/bin/bash
# usage: xbench.sh <label> <input> "<compress cmd using IN OUT>" "<decompress cmd using IN OUT>"
# TSV: label file raw comp enc_s dec_s enc_Ginstr dec_Ginstr peakMB_enc peakMB_dec load1 cmp
LABEL=$1; F=$2; CC=$3; DC=$4
W=${H50WORK:-$HOME/pipr-fable-bench/corpus/h50work}/xb.$$; mkdir -p $W
raw=$(stat -L -f %z "$F"); ld=$(sysctl -n vm.loadavg | awk "{print \$2}")
c=${CC//IN/$F}; c=${c//OUT/$W/c}
d=${DC//IN/$W/c}; d=${d//OUT/$W/d}
/usr/bin/time -l bash -c "$c" >/dev/null 2>$W/e1 || { echo -e "$LABEL\t$(basename $F)\t$raw\tENCFAIL"; tail -3 $W/e1; rm -rf $W; exit 1; }
/usr/bin/time -l bash -c "$d" >/dev/null 2>$W/e2 || { echo -e "$LABEL\t$(basename $F)\t$raw\tDECFAIL"; tail -3 $W/e2; rm -rf $W; exit 1; }
comp=$(stat -f %z $W/c); if cmp -s "$F" $W/d; then ok=PASS; else ok=FAIL; fi
es=$(awk "/ real /{print \$1}" $W/e1); ds=$(awk "/ real /{print \$1}" $W/e2)
ei=$(awk "/instructions retired/{print \$1}" $W/e1); di=$(awk "/instructions retired/{print \$1}" $W/e2)
p1=$(awk "/peak memory footprint/{print \$1}" $W/e1); p2=$(awk "/peak memory footprint/{print \$1}" $W/e2)
awk -v l="$LABEL" -v b="$(basename $F)" -v r=$raw -v c=$comp -v es=$es -v ds=$ds -v ei=$ei -v di=$di -v p1=$p1 -v p2=$p2 -v ld=$ld -v ok=$ok "BEGIN{printf \"%s\t%s\t%d\t%d\t%.2f\t%.2f\t%.1f\t%.1f\t%.0f\t%.0f\t%s\t%s\n\",l,b,r,c,es,ds,ei/1e9,di/1e9,p1/1048576,p2/1048576,ld,ok}"
rm -rf $W
