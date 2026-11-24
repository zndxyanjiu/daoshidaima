FJ=27;
x(1:FJ)=xlsread('桂山数据.xlsx','A2:A28');
y(1:FJ)=xlsread('桂山数据.xlsx','B2:B28');
scatter(x(1:FJ),y(1:FJ),20,'k','filled');
hold on;
 for  ii=1:length(x)
 text(x(ii),y(ii),num2str(ii));
 end
 xlabel('X-Coordinates/m');
 ylabel('Y-Coordinates/m');
 legend('Turbines');