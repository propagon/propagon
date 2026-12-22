; Windows installer (Inno Setup 6), run by build.py. Installs for the current user, without administrator rights.
[Setup]
AppId={{7E0C2B3A-6D0F-4B7E-9C55-1F2C7A9D6E10}
AppName=Propagon
AppVersion={#AppVersion}
AppPublisher=JuliaSpace LLC
AppPublisherURL=https://propagon.github.io
DefaultDirName={autopf}\Propagon
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.17763
OutputBaseFilename=Propagon-{#AppVersion}-windows-setup
SetupIconFile=icon.ico
UninstallDisplayIcon={app}\Propagon.exe
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
CloseApplications=yes

[Tasks]
Name: desktopicon; Description: "Add a shortcut to the desktop"; Flags: unchecked

[InstallDelete]
; files of an earlier version that this one no longer has
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\..\dist\Propagon\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{autoprograms}\Propagon"; Filename: "{app}\Propagon.exe"
Name: "{autodesktop}\Propagon"; Filename: "{app}\Propagon.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\Propagon.exe"; Description: "Start Propagon"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{localappdata}\Propagon"
