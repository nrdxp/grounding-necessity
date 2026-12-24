# Lean toolchain shell.
#
#   nix-shell lean.nix --run "lake build"
#
# elan reads `lean-toolchain` and fetches the pinned release on first use,
# which is why it is preferred over nixpkgs' lean4: the pin, not nixpkgs'
# current version, decides what Mathlib's oleans were built against.
let
  pkgs = import (builtins.fetchTarball {
    url = "https://github.com/nixos/nixpkgs/archive/fb7944c166a3b630f177938e478f0378e64ce108.tar.gz";
    sha256 = "sha256:1k5rlkipyc4n7jk8nfmzm1rg3i94zmr90k41yplxhnrb3fkk808j";
  }) { };
in
pkgs.mkShell {
  packages = [ pkgs.elan ];
}
