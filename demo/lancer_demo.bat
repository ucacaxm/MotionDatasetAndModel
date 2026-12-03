@echo off
REM Lance la demo webcam avec l'environnement conda "gtas".
REM Ce fichier doit rester en ASCII pur avec des fins de ligne CRLF : avec des accents,
REM chcp 65001 decale la lecture de cmd, et "call" saute (arret silencieux).
REM Installation (une seule fois, dans un Anaconda Prompt) :
REM   conda create -n gtas python=3.12
REM   conda activate gtas
REM   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
REM   pip install -r requirements.txt
cd /d "%~dp0"
call conda activate gtas || goto :erreur
chcp 65001 >nul
if not exist models\*.pt (
    echo Aucun modele : entrainement d'un modele avec toutes les donnees...
    python train.py --arch mlp || goto :erreur
)
python demo.py %*
if errorlevel 1 goto :erreur
goto :eof
:erreur
echo Erreur, voir les messages ci-dessus.
pause
