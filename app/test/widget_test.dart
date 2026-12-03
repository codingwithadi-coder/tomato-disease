import 'package:flutter_test/flutter_test.dart';
import 'package:tomato_doctor/main.dart';

void main() {
  testWidgets('home screen shows the main actions', (tester) async {
    await tester.pumpWidget(const TomatoDoctorApp());
    await tester.pump();

    expect(find.text('Tomato Doctor'), findsOneWidget);
    expect(find.text('Take a photo'), findsOneWidget);
    expect(find.text('Choose from gallery'), findsOneWidget);
    expect(find.text('On-device'), findsOneWidget);
    expect(find.text('Server'), findsOneWidget);
  });
}
