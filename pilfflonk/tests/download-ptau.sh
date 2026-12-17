#!/bin/sh
# Downloads the official powers-of-tau files of the tables in snarkjs's README
# (https://github.com/iden3/snarkjs#7-prepare-phase-2), and checks each against the README's
# blake2b-512, pinned below (pilfflonk/docs/README.md#tests):
#
#     pilfflonk/tests/download-ptau.sh [--curve bls12381|bn254] [<power>...]
#
# The curve is the build's (BLS12-381 by default; BN254 with the `bn254` feature):
# - bls12381: the BLS12-381 ceremony of 8 contributions, pot28_bls12381_0008_prepared_<k>.ptau
#   (pot28_bls12381_0008_prepared.ptau for 28);
# - bn254: the Hermez ceremony, powersOfTau28_hez_final_<k>.ptau (powersOfTau28_hez_final.ptau
#   for 28).
# The file of power k holds 2^(k+1) - 1 powers [τ^i]₁. They go to $PILFFLONK_PTAU_DIR, by default
# ${XDG_CACHE_HOME:-$HOME/.cache}/pilfflonk/ptau, where the tests look for them; the tests never
# download anything. Without powers, the ones the tests read: 12 (8191 powers [τ^i]₁; 7.1 MB on
# BLS12-381, 4.8 MB on BN254) and 19 (1,048,575; 906 MB, 604 MB, for the wraps' keys). CI reads
# BN254's 22 (8,388,607, 4.8 GB) in test-pilfflonk-bn254, for wrap-witness's blake3 wrap key.
# fibonacci-square's blake3 wrap reads 24 (33,554,431; 29 GB, 19 GB).
#
# A file already there is checked and kept if its hash is the README's; otherwise it is
# downloaded again. A download goes to a file of its own, renamed into place once checked.
set -eu

url=https://circom.info
dir="${PILFFLONK_PTAU_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/pilfflonk/ptau}"

curve=bls12381
if [ "${1:-}" = --curve ]; then
    curve=${2:-}
    shift $(($# < 2 ? $# : 2))
fi
case "$curve" in
bls12381 | bn254) ;;
*)
    echo "download-ptau.sh: --curve is bls12381 or bn254, not '$curve'" >&2
    exit 1
    ;;
esac

# The README's blake2b-512 of the file of each curve and power.
blake2b() {
    case "$curve:$1" in
    bls12381:8) echo fffe843b208aed905267ff0bd32e7751e61355017f3b8a98e2b23f9a6ad76ad07dc0c6ba4a8b489ad3556420352e0dcdc369fd1ddd9c3a5078e074a5ec9cb97f ;;
    bls12381:9) echo a9c9527834190085bbe68914c43cb271886ee149c40396c2e0a1fe45db2f73044d3892dd09325beceac2854923b1fe0fbd5cc2a1d6393ee8a3c0d2f825c7c4af ;;
    bls12381:10) echo adc12d7c0de2154234a8df11b72d91e57dc46bb4eef7c077ead2aea39e479d70fbbd43878b283190be2d2217903ac238778d58906afb50e64dbe8948939de20b ;;
    bls12381:11) echo 27c8b1c1b87fc0114177b5e6e29c1e23ccc45797cd30ad58611faca30ad099778cff45b2cb3cdc535467ca987d4c71ff0075a2a7a285a5a2b5b8be865e2ae691 ;;
    bls12381:12) echo 195a798f0f3ba1554a8602d95a0d3b463b908e825a0209f210624ab6a0f629efcd7921477a9f9fb1ba487bcdc47292db64d773cf62b5883afbc94c3eb31667b7 ;;
    bls12381:13) echo 4cd7447f677be4c34f068929f0c0324cda44bc843646d7439d1548d2149d2829e968a3cb8faf5c4840a3950b76a414f0768958c306a3060772322164b5086f4f ;;
    bls12381:14) echo c74e0651cacee1b36aa895a3473411382247ecd62e1c41a8ab0dc608d7e34821012be81e0fc749bc7094ffece53012c2292ffcaf0b999634e11cb347dde92b83 ;;
    bls12381:15) echo f670182192974e733793a57e9e04ef580a84160a6a7e2aa9bb51fd68be08aca538e1be90c3948b774ae12ee23ecee4dd4662ea25ec6589cbaa691a025f95590a ;;
    bls12381:16) echo 184911c768ad823b5bd5013a62b1c4a1f7daf1aada4e39f3a423adec7a8061aedb9e9f22fb27d177b30840868135aa21485c81d5e8f170e31e302d23443cfed2 ;;
    bls12381:17) echo 92abbeb7850d68100ffdeb4d473c3e5cc46a096befe7d0d5376b6bf8b0747549b1a2ae6f8cf77fe5a9b655393a6ca8bdf9ba11043b53da26e1a69de3b9c83fd4 ;;
    bls12381:18) echo 578c0841870ec3de4a630714a1702315422880d1cbafb577c416c0e73f87324575179039055d125d43a300f3ab5619bfcd1c9455efc0589be15b4ada29a6c435 ;;
    bls12381:19) echo 626f318613f37f5bd725189851d40a3c705480b27425b2820cff436ee5cc90ef1c15d1f113d2825c6b6d916e951f1299ea3c379fa356e9fd1eed9ef193a846c5 ;;
    bls12381:20) echo 2d4998e4963b7859c9ae5c891ac76b361a9a8c7d98cbc4040dbde66a7549ca11c4c810151dccbcac08a5c68c067df3773821351557d6b5b13aac3e66cddb99ff ;;
    bls12381:21) echo 6fe9b4e878ed1bbaf382ea1e37c441875048e66656ec1cfb7f1966b6be088ab032460050f5098c188410e0f6853dec8a5be1c0d7d46e822303e87a4565328f5f ;;
    bls12381:22) echo 66eb2663b0d1caba47952a951087e2718bec9fac8ee2b7ed55c865d9cb9383c4f55c229d722b3a321714cdd59e687d9f8532c75e0c187964c846cc73286ad43b ;;
    bls12381:23) echo 4287d386af8771552358a7405f36302e568d008eb2463915cbd4c908d13658db2bafdced7b089397f5f39569c391231e55f141afc9ed71fac0062fc214322536 ;;
    bls12381:24) echo 1cd54384db8f8401731d57dcad137bd08f2710be7c9644efbe160b092a73403cfd0aaf503fdc075545ed6ae613f76b7962d16bc8584154eac0f68fa48b7be3d4 ;;
    bls12381:25) echo 9e3979ac50cbb10f86d2fc46dcb4b5cb0005391d954d15fde23dc234d439f79f058eabd9368d3b718890e65d0e955ebae4b520f9e12f02ec4edd74c9c7a4e375 ;;
    bls12381:26) echo eca8a39f0ab90e96f4efe95d5d126b94d4fb6c73e09ec558eca03b8b9e4f2c4055772600db8ecf97c38ac909f6e41d4115f25b71731126957179412cbf728047 ;;
    bls12381:27) echo ca7472c7a55deb5c2b392fb6bb3a551d1c7fa833b448fdff1ca2e934f9cd002d6bb03489617fc094d80314048984f657e5df8428a0d96f0730ceed6a059a99bf ;;
    bls12381:28) echo 81c5bb7715c484f863a9a7e2ffe8341392e2505db0db08f5aa24a663b002d764633bedfff39d5eb240993ade6a60a7728baeaca26302b2a8a9b47b668c1e3a76 ;;
    bn254:8) echo d6a8fb3a04feb600096c3b791f936a578c4e664d262e4aa24beed1b7a9a96aa5eb72864d628db247e9293384b74b36ffb52ca8d148d6e1b8b51e279fdf57b583 ;;
    bn254:9) echo 94f108a80e81b5d932d8e8c9e8fd7f46cf32457e31462deeeef37af1b71c2c1b3c71fb0d9b59c654ec266b042735f50311f9fd1d4cadce47ab234ad163157cb5 ;;
    bn254:10) echo 6cfeb8cda92453099d20120bdd0e8a5c4e7706c2da9a8f09ccc157ed2464d921fd0437fb70db42104769efd7d6f3c1f964bcf448c455eab6f6c7d863e88a5849 ;;
    bn254:11) echo 47c282116b892e5ac92ca238578006e31a47e7c7e70f0baa8b687f0a5203e28ea07bbbec765a98dcd654bad618475d4661bfaec3bd9ad2ed12e7abc251d94d33 ;;
    bn254:12) echo ded2694169b7b08e898f736d5de95af87c3f1a64594013351b1a796dbee393bd825f88f9468c84505ddd11eb0b1465ac9b43b9064aa8ec97f2b73e04758b8a4a ;;
    bn254:13) echo 58efc8bf2834d04768a3d7ffcd8e1e23d461561729beaac4e3e7a47829a1c9066d5320241e124a1a8e8aa6c75be0ba66f65bc8239a0542ed38e11276f6fdb4d9 ;;
    bn254:14) echo eeefbcf7c3803b523c94112023c7ff89558f9b8e0cf5d6cdcba3ade60f168af4a181c9c21774b94fbae6c90411995f7d854d02ebd93fb66043dbb06f17a831c1 ;;
    bn254:15) echo 982372c867d229c236091f767e703253249a9b432c1710b4f326306bfa2428a17b06240359606cfe4d580b10a5a1f63fbed499527069c18ae17060472969ae6e ;;
    bn254:16) echo 6a6277a2f74e1073601b4f9fed6e1e55226917efb0f0db8a07d98ab01df1ccf43eb0e8c3159432acd4960e2f29fe84a4198501fa54c8dad9e43297453efec125 ;;
    bn254:17) echo 6247a3433948b35fbfae414fa5a9355bfb45f56efa7ab4929e669264a0258976741dfbe3288bfb49828e5df02c2e633df38d2245e30162ae7e3bcca5b8b49345 ;;
    bn254:18) echo 7e6a9c2e5f05179ddfc923f38f917c9e6831d16922a902b0b4758b8e79c2ab8a81bb5f29952e16ee6c5067ed044d7857b5de120a90704c1d3b637fd94b95b13e ;;
    bn254:19) echo bca9d8b04242f175189872c42ceaa21e2951e0f0f272a0cc54fc37193ff6648600eaf1c555c70cdedfaf9fb74927de7aa1d33dc1e2a7f1a50619484989da0887 ;;
    bn254:20) echo 89a66eb5590a1c94e3f1ee0e72acf49b1669e050bb5f93c73b066b564dca4e0c7556a52b323178269d64af325d8fdddb33da3a27c34409b821de82aa2bf1a27b ;;
    bn254:21) echo 9aef0573cef4ded9c4a75f148709056bf989f80dad96876aadeb6f1c6d062391f07a394a9e756d16f7eb233198d5b69407cca44594c763ab4a5b67ae73254678 ;;
    bn254:22) echo 0d64f63dba1a6f11139df765cb690da69d9b2f469a1ddd0de5e4aa628abb28f787f04c6a5fb84a235ec5ea7f41d0548746653ecab0559add658a83502d1cb21b ;;
    bn254:23) echo 3063a0bd81d68711197c8820a92466d51aeac93e915f5136d74f63c394ee6d88c5e8016231ea6580bec02e25d491f319d92e77f5c7f46a9caa8f3b53c0ea544f ;;
    bn254:24) echo fa404d140d5819d39984833ca5ec3632cd4995f81e82db402371a4de7c2eae8687c62bc632a95b0c6aadba3fb02680a94e09174b7233ccd26d78baca2647c733 ;;
    bn254:25) echo 0377d860cdb09a8a31ea1b0b8c04335614c8206357181573bf294c25d5ca7dff72387224fbd868897e6769f7805b3dab02854aec6d69d7492883b5e4e5f35eeb ;;
    bn254:26) echo 418dee4a74b9592198bd8fd02ad1aea76f9cf3085f206dfd7d594c9e264ae919611b1459a1cc920c2f143417744ba9edd7b8d51e44be9452344a225ff7eead19 ;;
    bn254:27) echo 10ffd99837c512ef99752436a54b9810d1ac8878d368fb4b806267bdd664b4abf276c9cd3c4b9039a1fa4315a0c326c0e8e9e8fe0eb588ffd4f9021bf7eae1a1 ;;
    bn254:28) echo 55c77ce8562366c91e7cda394cf7b7c15a06c12d8c905e8b36ba9cf5e13eb37d1a429c589e8eaba4c591bc4b88a0e2828745a53e170eac300236f5c1a326f41a ;;
    *) return 1 ;;
    esac
}

name() {
    case "$curve:$1" in
    bls12381:28) echo pot28_bls12381_0008_prepared.ptau ;;
    bls12381:*) printf 'pot28_bls12381_0008_prepared_%02d.ptau\n' "$1" ;;
    bn254:28) echo powersOfTau28_hez_final.ptau ;;
    bn254:*) printf 'powersOfTau28_hez_final_%02d.ptau\n' "$1" ;;
    esac
}

checks() {
    [ "$(b2sum "$1" | cut -d' ' -f1)" = "$2" ]
}

[ $# -ge 1 ] || set -- 12 19
mkdir -p "$dir"
for power in "$@"; do
    power=${power#0}
    expected=$(blake2b "$power") || {
        echo "download-ptau.sh: no file of power $power in the README's table of $curve (8 to 28)" >&2
        exit 1
    }
    file="$dir/$(name "$power")"
    if [ -f "$file" ] && checks "$file" "$expected"; then
        echo "$file: present, blake2b checked"
        continue
    fi
    partial="$file.$$.partial"
    trap 'rm -f "$partial"' EXIT
    echo "downloading $url/$(name "$power") to $file"
    curl -fsSL --retry 3 -o "$partial" "$url/$(name "$power")"
    if ! checks "$partial" "$expected"; then
        echo "download-ptau.sh: $url/$(name "$power") does not have the README's blake2b" >&2
        exit 1
    fi
    mv "$partial" "$file"
    trap - EXIT
    echo "$file: downloaded, blake2b checked"
done
