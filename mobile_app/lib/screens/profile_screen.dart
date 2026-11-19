import 'package:cloud_firestore/cloud_firestore.dart';
import 'package:firebase_auth/firebase_auth.dart';
import 'package:flutter/material.dart';

import '../services/api_service.dart';
import '../services/settings_service.dart';
import '../services/tts_service.dart';

/// User Profile & Personalization module.
class ProfileScreen extends StatefulWidget {
  const ProfileScreen({super.key});

  @override
  State<ProfileScreen> createState() => _ProfileScreenState();
}

class _ProfileScreenState extends State<ProfileScreen> {
  final _user = FirebaseAuth.instance.currentUser!;
  late final _name = TextEditingController(text: _user.displayName ?? '');
  late final _server = TextEditingController(text: SettingsService.instance.serverUrl.value);
  String? _serverStatus;

  SettingsService get _svc => SettingsService.instance;

  void _update(AppSettings s) {
    _svc.save(_user.uid, s);
    setState(() {});
  }

  Future<void> _saveName() async {
    await _user.updateDisplayName(_name.text.trim());
    await FirebaseFirestore.instance
        .collection('users')
        .doc(_user.uid)
        .set({'displayName': _name.text.trim()}, SetOptions(merge: true));
    if (mounted) {
      ScaffoldMessenger.of(context).showSnackBar(const SnackBar(content: Text('Name saved')));
    }
  }

  Future<void> _testServer() async {
    await _svc.setServerUrl(_server.text);
    setState(() => _serverStatus = 'Testing…');
    final ok = await ApiService.instance.health();
    setState(() => _serverStatus = ok ? '✅ Connected, model loaded' : '❌ Not reachable / model not loaded');
  }

  @override
  Widget build(BuildContext context) {
    final s = _svc.settings.value;
    final t = Theme.of(context).textTheme;
    return Scaffold(
      appBar: AppBar(title: const Text('Profile & Settings')),
      body: ListView(
        padding: const EdgeInsets.all(16),
        children: [
          Text(_user.email ?? '', style: t.bodySmall),
          const SizedBox(height: 8),
          Row(children: [
            Expanded(
                child: TextField(
                    controller: _name, decoration: const InputDecoration(labelText: 'Display name'))),
            IconButton(onPressed: _saveName, icon: const Icon(Icons.save)),
          ]),
          const Divider(height: 32),
          Text('Language output', style: t.titleMedium),
          SegmentedButton<String>(
            segments: const [
              ButtonSegment(value: 'ms', label: Text('Bahasa Melayu')),
              ButtonSegment(value: 'en', label: Text('English')),
            ],
            selected: {s.language},
            onSelectionChanged: (v) => _update(s.copyWith(language: v.first)),
          ),
          const SizedBox(height: 16),
          Text('Text size (${s.textScale.toStringAsFixed(1)}x)', style: t.titleMedium),
          Slider(
              value: s.textScale,
              min: 0.8,
              max: 2.0,
              divisions: 12,
              onChanged: (v) => setState(() => _svc.settings.value = s.copyWith(textScale: v)),
              onChangeEnd: (v) => _update(s.copyWith(textScale: v))),
          Text('Speech speed (${s.speechRate.toStringAsFixed(2)})', style: t.titleMedium),
          Slider(
              value: s.speechRate,
              min: 0.2,
              max: 1.0,
              divisions: 8,
              onChanged: (v) => setState(() => _svc.settings.value = s.copyWith(speechRate: v)),
              onChangeEnd: (v) => _update(s.copyWith(speechRate: v))),
          Align(
            alignment: Alignment.centerLeft,
            child: OutlinedButton.icon(
              onPressed: () => TtsService.instance
                  .speak(s.language == 'en' ? 'Hello, how are you?' : 'Apa khabar?'),
              icon: const Icon(Icons.volume_up),
              label: const Text('Test voice'),
            ),
          ),
          SwitchListTile(
            title: const Text('Speak result automatically'),
            value: s.autoSpeak,
            onChanged: (v) => _update(s.copyWith(autoSpeak: v)),
          ),
          SwitchListTile(
            title: const Text('Help improve recognition'),
            subtitle: const Text(
                'Allow the server to keep my sign clips so administrators can use them to retrain the model.'),
            value: s.shareClips,
            onChanged: (v) => _update(s.copyWith(shareClips: v)),
          ),
          const Divider(height: 32),
          Text('Server address', style: t.titleMedium),
          const SizedBox(height: 8),
          TextField(
              controller: _server,
              decoration: const InputDecoration(hintText: 'http://192.168.x.x:5000')),
          const SizedBox(height: 8),
          Row(children: [
            OutlinedButton(onPressed: _testServer, child: const Text('Save & test')),
            const SizedBox(width: 12),
            if (_serverStatus != null) Expanded(child: Text(_serverStatus!)),
          ]),
          const Divider(height: 32),
          FilledButton.tonalIcon(
            onPressed: () => FirebaseAuth.instance.signOut(),
            icon: const Icon(Icons.logout),
            label: const Text('Sign out'),
          ),
        ],
      ),
    );
  }
}
