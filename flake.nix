{
  description = "Team capture-the-flag arena for learned and hand-written Teeworlds agents";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.11";

  outputs =
    { self, nixpkgs }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
      ];
      forAll = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      packages = forAll (pkgs: rec {
        teeworlds-src = pkgs.applyPatches {
          name = "teeworlds-arena-src";
          src = pkgs.fetchFromGitHub {
            owner = "teeworlds";
            repo = "teeworlds";
            tag = "0.7.5";
            fetchSubmodules = true;
            hash = "sha256-n+PVbFqiF6/OnjTuV+yhOIR/IPRTAy//R8u8GqueKdA=";
          };
          patches = [ ./patches/teeworlds-arena.patch ];
        };

        native = pkgs.stdenv.mkDerivation {
          pname = "arena-native";
          version = "0.1.0";
          src = ./native;
          nativeBuildInputs = [
            pkgs.cmake
            pkgs.ninja
            pkgs.python3
          ];
          buildInputs = [ pkgs.zlib ];
          TEEWORLDS_SRC = teeworlds-src;
        };

        default = pkgs.python3Packages.buildPythonApplication {
          pname = "arena";
          version = "0.1.0";
          pyproject = true;
          src = pkgs.lib.fileset.toSource {
            root = ./.;
            fileset = pkgs.lib.fileset.unions [
              ./pyproject.toml
              ./arena
              ./tests
              ./agents
            ];
          };
          build-system = [ pkgs.python3Packages.setuptools ];
          dependencies = [ pkgs.python3Packages.numpy ];
          nativeCheckInputs = [ pkgs.python3Packages.pytestCheckHook ];
          preCheck = ''
            export ARENA_LIBRARY=${native}/lib/libarena.so ARENA_DATA=${teeworlds-src}/datasrc
          '';
          makeWrapperArgs = [
            "--set-default"
            "ARENA_LIBRARY"
            "${native}/lib/libarena.so"
            "--set-default"
            "ARENA_DATA"
            "${teeworlds-src}/datasrc"
            "--suffix"
            "PATH"
            ":"
            "${pkgs.lib.makeBinPath [ pkgs.ddnet ]}"
          ];
          meta.mainProgram = "arena";
        };
      });

      devShells = forAll (
        pkgs:
        let
          own = self.packages.${pkgs.stdenv.hostPlatform.system};
          shell =
            pythonPackages:
            pkgs.mkShell {
              packages = [
                (pkgs.python3.withPackages pythonPackages)
                pkgs.cmake
                pkgs.ninja
                pkgs.ddnet
              ];
              buildInputs = [ pkgs.zlib ];
              TEEWORLDS_SRC = own.teeworlds-src;
              ARENA_DATA = "${own.teeworlds-src}/datasrc";
              ARENA_LIBRARY = "${own.native}/lib/libarena.so";
              shellHook = ''export PYTHONPATH="$PWD''${PYTHONPATH:+:$PYTHONPATH}"'';
            };
        in
        {
          default = shell (p: [
            p.numpy
            p.pytest
          ]);
          train = shell (p: [
            p.numpy
            p.pytest
            p.torch
          ]);
        }
      );

      formatter = forAll (pkgs: pkgs.nixfmt-rfc-style);
    };
}
