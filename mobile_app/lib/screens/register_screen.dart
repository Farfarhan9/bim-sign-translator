import 'package:cloud_firestore/cloud_firestore.dart';
import 'package:firebase_auth/firebase_auth.dart';
import 'package:flutter/material.dart';

class RegisterScreen extends StatefulWidget {
  const RegisterScreen({super.key});

  @override
  State<RegisterScreen> createState() => _RegisterScreenState();
}

class _RegisterScreenState extends State<RegisterScreen> {
  final _name = TextEditingController();
  final _email = TextEditingController();
  final _pass = TextEditingController();
  String _role = 'deaf'; // deaf / hard_of_hearing / hearing
  bool _busy = false;
  String? _error;

  Future<void> _register() async {
    if (_name.text.trim().isEmpty) {
      setState(() => _error = 'Please enter your name');
      return;
    }
    setState(() {
      _busy = true;
      _error = null;
    });
    try {
      final cred = await FirebaseAuth.instance.createUserWithEmailAndPassword(
          email: _email.text.trim(), password: _pass.text);
      await cred.user!.updateDisplayName(_name.text.trim());
      await FirebaseFirestore.instance.collection('users').doc(cred.user!.uid).set({
        'displayName': _name.text.trim(),
        'email': _email.text.trim(),
        'userType': _role,
        'createdAt': FieldValue.serverTimestamp(),
      }, SetOptions(merge: true));
      if (mounted) Navigator.pop(context); // AuthGate now shows the app
    } on FirebaseAuthException catch (e) {
      setState(() => _error = e.message);
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Create account')),
      body: ListView(
        padding: const EdgeInsets.all(24),
        children: [
          TextField(controller: _name, decoration: const InputDecoration(labelText: 'Full name')),
          const SizedBox(height: 12),
          TextField(
              controller: _email,
              keyboardType: TextInputType.emailAddress,
              decoration: const InputDecoration(labelText: 'Email')),
          const SizedBox(height: 12),
          TextField(
              controller: _pass,
              obscureText: true,
              decoration: const InputDecoration(labelText: 'Password (min 6 characters)')),
          const SizedBox(height: 12),
          DropdownButtonFormField<String>(
            value: _role,
            decoration: const InputDecoration(labelText: 'I am'),
            items: const [
              DropdownMenuItem(value: 'deaf', child: Text('Deaf')),
              DropdownMenuItem(value: 'hard_of_hearing', child: Text('Hard of hearing')),
              DropdownMenuItem(value: 'hearing', child: Text('Hearing (family / staff / friend)')),
            ],
            onChanged: (v) => setState(() => _role = v!),
          ),
          if (_error != null)
            Padding(
              padding: const EdgeInsets.only(top: 12),
              child: Text(_error!, style: const TextStyle(color: Colors.red)),
            ),
          const SizedBox(height: 20),
          FilledButton(
            onPressed: _busy ? null : _register,
            child: Padding(
              padding: const EdgeInsets.all(12),
              child: Text(_busy ? 'Creating…' : 'Register'),
            ),
          ),
        ],
      ),
    );
  }
}
