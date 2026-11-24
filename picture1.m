windSpeeds=xlsread('桂山风向.xlsx','B1:B186');
windDirections=xlsread('桂山风向.xlsx','A1:A186');

polarhistogram(windSpeeds,'Normalization','pdf','DisplayStyle','stairs')