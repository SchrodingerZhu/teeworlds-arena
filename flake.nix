{
  description = "Arena for learned and hand-written agents in Teeworlds and DDNet games";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.11";

  outputs =
    { self, nixpkgs }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
      ];
      forAll = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
      nativeSource =
        pkgs: game:
        pkgs.lib.fileset.toSource {
          root = ./native;
          fileset = pkgs.lib.fileset.unions [
            ./native/common
            game
          ];
        };
      # Where the Python package finds the library and the data of each game.
      environment = own: {
        ARENA_CTF_LIBRARY = "${own.native-ctf}/lib/libarena-ctf.so";
        ARENA_CTF_DATA = "${own.teeworlds-src}/datasrc";
        ARENA_SOLOFNG_LIBRARY = "${own.native-solofng}/lib/libarena-solofng.so";
        ARENA_SOLOFNG_DATA = "${own.solofng-data}/data";
      };
    in
    {
      packages = forAll (pkgs: rec {
        teeworlds-src = pkgs.applyPatches {
          name = "teeworlds-src";
          src = pkgs.fetchFromGitHub {
            owner = "teeworlds";
            repo = "teeworlds";
            tag = "0.7.5";
            fetchSubmodules = true;
            hash = "sha256-n+PVbFqiF6/OnjTuV+yhOIR/IPRTAy//R8u8GqueKdA=";
          };
          patches = [ ./patches/teeworlds.patch ];
        };

        native-ctf = pkgs.stdenv.mkDerivation {
          pname = "arena-ctf";
          version = "0.2.0";
          src = nativeSource pkgs ./native/ctf;
          cmakeDir = "../ctf";
          nativeBuildInputs = [
            pkgs.cmake
            pkgs.ninja
            pkgs.python3
          ];
          buildInputs = [ pkgs.zlib ];
          TEEWORLDS_SRC = teeworlds-src;
        };

        # The server uses the dependencies of the DDNet release that it is based on.
        ddnet-insta = pkgs.ddnet-server.overrideAttrs {
          pname = "ddnet-insta";
          version = "0-unstable-2026-12-14";
          src = pkgs.fetchFromGitHub {
            owner = "ddnet-insta";
            repo = "ddnet-insta";
            rev = "0516293e49780b460fbdba03aad0fac9bc632b6a";
            fetchSubmodules = true;
            hash = "sha256-CrxBPIOOiMayhtWxFt7M4JcdkgGdijHbVyqRbpzydfM=";
          };
          patches = [ ./patches/ddnet-insta.patch ];
          ninjaFlags = [ "game-server-library" ];
          doCheck = false;
          installPhase = ''
            runHook preInstall
            install -Dt $out/lib libddnet-insta-server.so
            mkdir $out/include
            for folder in ../src src; do
              (cd $folder && find . -name '*.h' -exec cp --parents -t $out/include {} +)
            done
            runHook postInstall
          '';
          postInstall = "";
          meta = { };
        };

        # Maps and an empty folder that the server uses to recognize its data.
        solofng-data =
          let
            maps = pkgs.fetchFromGitHub {
              owner = "ddnet-insta";
              repo = "maps";
              rev = "bad671ab7340882201988b13c4d90515baeff350";
              hash = "sha256-QPPGxk4WMdzTj4Ufx8q1V/Mlf01N0eDE6fCllw1quKQ=";
            };
          in
          pkgs.runCommand "solofng-data" { } ''
            install -Dt $out/data/maps ${maps}/maps/*solofng*.map
            install -Dt $out/data/maps7 ${maps}/maps7/*solofng*.map
            mkdir $out/data/mapres
          '';

        native-solofng = pkgs.stdenv.mkDerivation {
          pname = "arena-solofng";
          version = "0.2.0";
          src = nativeSource pkgs ./native/solofng;
          cmakeDir = "../solofng";
          nativeBuildInputs = [
            pkgs.cmake
            pkgs.ninja
          ];
          DDNET_INSTA = ddnet-insta;
        };

        default = pkgs.python3Packages.buildPythonApplication rec {
          pname = "arena";
          version = "0.2.0";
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
          env = environment self.packages.${pkgs.stdenv.hostPlatform.system};
          makeWrapperArgs =
            pkgs.lib.concatLists (
              pkgs.lib.mapAttrsToList (name: value: [
                "--set-default"
                name
                value
              ]) env
            )
            ++ [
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
            pkgs.mkShell (
              environment own
              // {
                packages = [
                  (pkgs.python3.withPackages pythonPackages)
                  pkgs.cmake
                  pkgs.ninja
                  pkgs.ddnet
                ];
                buildInputs = [ pkgs.zlib ];
                TEEWORLDS_SRC = own.teeworlds-src;
                DDNET_INSTA = own.ddnet-insta;
                shellHook = ''export PYTHONPATH="$PWD''${PYTHONPATH:+:$PYTHONPATH}"'';
              }
            );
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
