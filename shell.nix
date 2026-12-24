# Essay / PDF rendering shell (Quarto + TeXLive).
# The Lean formalization builds separately via `nix-shell lean.nix --run "lake build"`.
let
  pkgs = import (builtins.fetchTarball {
    url = "https://github.com/nixos/nixpkgs/archive/fb7944c166a3b630f177938e478f0378e64ce108.tar.gz";
    sha256 = "sha256:1k5rlkipyc4n7jk8nfmzm1rg3i94zmr90k41yplxhnrb3fkk808j";
  }) { };
in
with pkgs;
mkShell {
  packages = [
    quarto
    (texlive.combine {
      inherit (texlive)
        scheme-medium pgfplots standalone tools
        tcolorbox fontawesome5 environ pgfopts tikzfill pdfcol framed
        enumitem;
    })
  ];
}
