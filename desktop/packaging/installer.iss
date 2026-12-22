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

[Code]
var
  Cities: TInputOptionWizardPage;

function CacheFolder: String;
begin
  Result := ExpandConstant('{localappdata}\Propagon\Cache');
end;

procedure InitializeWizard;
begin
  Cities := CreateInputOptionPage(wpSelectTasks, 'City library', 'Which cities should Propagon download?',
    'The Propagon Atlas on Zenodo holds ray-traced channels of 100 cities at 3.5 to 140 GHz. ' +
    'Propagon downloads them in the background after it starts. You can add or remove cities later.', True, False);
  Cities.Add('Starter set: 9 cities, 162 MB');
  Cities.Add('All 100 cities, 4.8 GB');
  Cities.Add('Nothing now');
  Cities.SelectedValueIndex := 0;
end;

{ an update keeps the earlier answer }
function ShouldSkipPage(PageID: Integer): Boolean;
begin
  Result := (PageID = Cities.ID) and FileExists(CacheFolder + '\library.json');
end;

{ the app reads the answer when it starts; without the wizard, /CITIES=starter, all or none gives it }
procedure CurStepChanged(CurStep: TSetupStep);
var
  Answer: String;
begin
  if CurStep <> ssPostInstall then exit;
  Answer := ExpandConstant('{param:CITIES|}');
  if (Answer = '') and not WizardSilent and not ShouldSkipPage(Cities.ID) then
    case Cities.SelectedValueIndex of
      0: Answer := 'starter';
      1: Answer := 'all';
      2: Answer := 'none';
    end;
  if (Answer <> '') and ForceDirectories(CacheFolder) then
    SaveStringToFile(CacheFolder + '\library-choice.txt', Answer, False);
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Atlas: String;
begin
  Atlas := GetEnv('USERPROFILE') + '\.cache\propagon\atlas';
  if (CurUninstallStep = usPostUninstall) and not UninstallSilent and DirExists(Atlas) then
    if MsgBox('Also delete the downloaded cities? Propagon for Python uses the same files.', mbConfirmation, MB_YESNO or MB_DEFBUTTON2) = IDYES then
      DelTree(Atlas, True, True, True);
end;

[UninstallDelete]
Type: filesandordirs; Name: "{localappdata}\Propagon"
