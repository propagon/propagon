// Registers the native plugins used by src/host.js on window.Capacitor.Plugins.
import { App } from '@capacitor/app';
import { Filesystem } from '@capacitor/filesystem';
import { Geolocation } from '@capacitor/geolocation';
import { Haptics } from '@capacitor/haptics';
import { Share } from '@capacitor/share';

Object.assign(window.Capacitor.Plugins, { App, Filesystem, Geolocation, Haptics, Share });
