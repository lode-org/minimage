project(
  'minimage',
  ['c', 'cpp'],
  version: run_command('scripts/crate_version.py', check: true).stdout().strip(),
  meson_version: '>=1.2.0',
  license: 'MIT',
  default_options: [
    'buildtype=debugoptimized',
    'warning_level=2',
    'c_std=c11',
    'cpp_std=c++17',
  ],
)

cc = meson.get_compiler('c')
cargo_prog = find_program('cargo', required: true)
py = find_program('python3', 'python')
_install = not meson.is_subproject()
_msproot = meson.project_source_root()
_mbproot = meson.project_build_root()

if host_machine.system() == 'windows'
  cargo_shared = 'minimage.dll'
  cargo_static = 'minimage.lib'
else
  _so = host_machine.system() == 'darwin' ? '.dylib' : '.so'
  cargo_shared = 'libminimage' + _so
  cargo_static = 'libminimage.a'
endif

_profile = get_option('buildtype') == 'debug' ? 'debug' : 'release'

# Native Rust and C objects use the consumer's linker and libc.
# CARGO_TARGET_<TRIPLE>_LINKER selects that driver. On MSVC the last
# entry of cc.cmd_array() is cl, and rustc then links build scripts with
# the compiler driver (LNK2001: memcpy, mainCRTStartup, __CxxFrameHandler3).
# Leave the variable unset so rustc keeps link.exe.
rustc_prog = find_program('rustc', required: true)
_rust_target = run_command(
  py, '-c', 'import os; print(os.environ.get("CARGO_BUILD_TARGET", "").strip())', check: true,
).stdout().strip()
if _rust_target == ''
  foreach line : run_command(rustc_prog, '-vV', check: true).stdout().split('\n')
    if line.startswith('host: ')
      _rust_target = line.substring(6).strip()
    endif
  endforeach
endif
if _rust_target == ''
  error('rustc did not report its host target')
endif
_rust_target_name = _rust_target.endswith('.json') ? run_command(
  py, '-c', 'import sys; from pathlib import Path; print(Path(sys.argv[1]).stem)', _rust_target, check: true,
).stdout().strip() : _rust_target
_rust_linker_key = 'CARGO_TARGET_' + _rust_target_name.to_upper().replace('-', '_') + '_LINKER'
_cargo_env = {}
if cc.get_argument_syntax() != 'msvc'
  _cargo_env = {_rust_linker_key: cc.cmd_array()[-1]}
  message('Cargo linker ' + _rust_linker_key + '=' + cc.cmd_array()[-1])
else
  message('Cargo linker unset (MSVC)')
endif
_linker_report = meson.project_build_root() / 'cargo-linker.env.json'
run_command(
  py,
  _msproot / 'scripts' / 'check-cargo-linker.py',
  '--write-report',
  _linker_report,
  cc.get_argument_syntax(),
  _rust_target_name,
  _rust_linker_key,
  cc.cmd_array()[-1],
  check: true,
)
_rust_sources = run_command(
  py, '-c',
  'from pathlib import Path; print("\\n".join(str(p) for p in sorted(Path("src").rglob("*.rs"))))',
  check: true,
).stdout().strip().split('\n')

# Cargo.lock names one rgsafemath-core. Beside another accepted version, that
# entry is updated, and every other crate keeps its locked version.
minimage_cargo = custom_target(
  'minimage-cargo',
  input: files(
    'Cargo.toml',
    'src/lib.rs',
    'src/cell.rs',
    'src/error.rs',
    'src/batch.rs',
    'src/images.rs',
    'src/pairs.rs',
    'src/capi.rs',
  ),
  depend_files: files('Cargo.lock') + files(_rust_sources),
  output: [cargo_shared, cargo_static],
  command: [
    py, '-c',
    'import os, shutil, subprocess, sys; from pathlib import Path; ' +
    'cargo, src, target, profile, shared, archive, out_s, out_a = sys.argv[1:9]; ' +
    'cmd = [cargo, "rustc", "--lib", "--manifest-path", str(Path(src) / "Cargo.toml"), ' +
    '"--target-dir", target, "--features", "capi"]; ' +
    'fits = [cargo, "tree", "--locked", "--depth", "0", "--quiet"]; ' +
    'update = [cargo, "update", "-p", "rgsafemath-core"]; ' +
    'os.environ.get("CARGO_NET_OFFLINE") == "true" and update.append("--offline"); ' +
    'null = subprocess.DEVNULL; ' +
    'locked = Path(src, "Cargo.lock").is_file(); ' +
    'locked and subprocess.call(fits, cwd=src, stdout=null, stderr=null) != 0 and ' +
    'subprocess.call(update, cwd=src); ' +
    'locked and cmd.append("--locked"); ' +
    'profile == "release" and cmd.append("--release"); ' +
    'rustc = ["--crate-type=cdylib", "--crate-type=staticlib"]; ' +
    'shared.endswith(".so") and rustc.append("-Clink-arg=-Wl,-soname," + shared); ' +
    'shared.endswith(".dylib") and rustc.append("-Clink-arg=-Wl,-install_name," + chr(64) + "rpath/" + shared); ' +
    'cmd.extend(["--"] + rustc); subprocess.check_call(cmd, cwd=src); ' +
    'ct = os.environ.get("CARGO_BUILD_TARGET", "").strip(); ' +
    'sub = Path(ct).stem if ct.endswith(".json") else ct; ' +
    'built = (Path(target) / sub / profile) if sub else (Path(target) / profile); ' +
    'shutil.copy2(built / shared, out_s); shutil.copy2(built / archive, out_a)',
    cargo_prog.full_path(),
    _msproot,
    _mbproot / 'cargo-target',
    _profile,
    cargo_shared,
    cargo_static,
    '@OUTPUT0@',
    '@OUTPUT1@',
  ],
  env: _cargo_env,
  build_by_default: true,
  install: _install,
  install_dir: [get_option('libdir'), get_option('libdir')],
)

rust_sys = [dependency('threads')]
if host_machine.system() == 'linux'
  rust_sys += [
    cc.find_library('dl', required: true),
    cc.find_library('m', required: true),
  ]
elif host_machine.system() == 'darwin'
  rust_sys += [cc.find_library('m', required: true)]
elif host_machine.system() == 'windows'
  rust_sys += [
    cc.find_library('ws2_32', required: true),
    cc.find_library('userenv', required: true),
    cc.find_library('bcrypt', required: true),
    cc.find_library('ntdll', required: true),
  ]
endif

minimage_built_h = custom_target(
  'minimage-built-h',
  input: minimage_cargo,
  output: 'minimage_built.h',
  command: [
    py,
    '-c',
    'from pathlib import Path; Path("@OUTPUT@").write_text("#pragma once\\n")',
  ],
  build_by_default: true,
)

_use_static = meson.is_subproject() or get_option('default_library') == 'static'
_link_idx = _use_static ? 1 : 0

minimage_dep = declare_dependency(
  link_args: [minimage_cargo[_link_idx].full_path()],
  sources: minimage_built_h,
  include_directories: include_directories('include'),
  dependencies: rust_sys,
  version: meson.project_version(),
)
meson.override_dependency('minimage', minimage_dep)

# The headers alone, for a host that loads the library at run time and
# links nothing. packaging/minimage-headers/meson.build declares the same
# dependency without cargo, for a host that builds no Rust.
minimage_headers_dep = declare_dependency(
  include_directories: include_directories('include'),
  version: meson.project_version(),
)
meson.override_dependency('minimage-headers', minimage_headers_dep)

if _install
  install_headers('include/minimage.h', 'include/minimage.hpp', 'include/minimage_abi.hpp')
  pkg = import('pkgconfig')
  pkg.generate(
    name: 'minimage',
    filebase: 'minimage',
    description: 'Minimum-image convention for periodic parallelepiped cells',
    version: meson.project_version(),
    url: 'https://github.com/lode-org/minimage',
    libraries: ['-L${libdir}', '-lminimage'],
    libraries_private: rust_sys,
    subdirs: '.',
  )
endif

if get_option('with_tests')
  test(
    'cargo-linker-env',
    py,
    args: [
      _msproot / 'scripts' / 'check-cargo-linker.py',
      '--meson-root',
      meson.global_build_root(),
      meson.project_build_root(),
    ],
    timeout: 60,
  )
  test(
    'cargo-tests',
    cargo_prog,
    args: ['test', '--manifest-path', _msproot / 'Cargo.toml'],
    timeout: 300,
  )
  # Hosts that have the headers and no library on their link line: they
  # load the shared library by path, negotiate the ABI, and compare the
  # operations table with the direct entry points.
  if host_machine.system() != 'windows'
    _dl = cc.find_library('dl', required: false)
    _abi_host_c = executable(
      'abi_host_c',
      'tests/c/abi_host.c',
      c_args: ['-D_DEFAULT_SOURCE'],
      dependencies: [minimage_headers_dep, _dl, cc.find_library('m', required: false)],
      install: false,
    )
    _abi_host_cpp = executable(
      'abi_host_cpp',
      'tests/cpp/abi_host.cpp',
      dependencies: [minimage_headers_dep, _dl],
      install: false,
    )
    test(
      'abi-host-c',
      _abi_host_c,
      args: [minimage_cargo[0].full_path()],
      depends: minimage_cargo,
    )
    test(
      'abi-host-cpp',
      _abi_host_cpp,
      args: [minimage_cargo[0].full_path()],
      depends: minimage_cargo,
    )
  endif
endif

if get_option('with_examples')
  subdir('examples')
endif
