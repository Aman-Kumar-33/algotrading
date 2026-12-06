# -*- mode: python ; coding: utf-8 -*-


a = Analysis(
    ['../scripts/both_systems.py'],
    pathex=['..'],
    binaries=[],
    datas=[('D:/Business/algo trading/v17 anthropic/second-system/frontend/dashboard-react/dist', 'frontend/dashboard-react/dist')],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

# onedir, not onefile: onefile re-extracts its whole payload to a temp folder on EVERY launch (measured at
# ~45s for this bundle's size) - fatal for a supervisor that launches itself 7 times a day (itself + 6 child
# systems) and must have all 6 up and listening before 09:15. onedir's exe starts directly off disk, no
# extraction step.
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='all3systems',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='all3systems',
)
