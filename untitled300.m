% 数据输入
wind_change = [-10 -9 -8 -7 -6 -5 -4 -3 -2 -1 0 1 2 3 4 5 6 7 8 9 10];
fitness1 = [115.69 116.2 116.4 116.6 116.8 117.0 117.3 117.6 117.9 118.2 119.5 120.0 120.5 121.0 122.0 125.0 126.0 127.0 128.0 129.0 131.0];
fitness2 = [116.23 116.3 116.9 117.1 117.3 118.2 118.3 119.0 119.5 120.0 122.0 123.0 124.0 125.0 126.0 132.0 133.0 134.0 135.0 135.5 136.0];
fitness3 = [117.0 117.2 117.8 118.3 118.6 119.3 119.7 119.8 120.2 120.6 123.0 124.0 125.0 126.0 127.0 128.0 128.5 129.0 129.5 130.0 130.5];

% 创建图形
figure('Position', [100 100 800 600], 'Color', 'w');

% Nature/Science风格配色
colors = [
    0.49 0.18 0.56;   % 紫
    0.00 0.45 0.74;   % 蓝
    0.47 0.67 0.19   % 绿
    
];

% 绘制曲线（带标记点）
lineWidth = 2.5;
markerSize = 8;
p1 = plot(wind_change, fitness1, '-', 'Color', colors(1,:), 'LineWidth', lineWidth,...
          'MarkerSize', markerSize, 'MarkerFaceColor', colors(1,:));
hold on;
p2 = plot(wind_change, fitness2, '-', 'Color', colors(2,:), 'LineWidth', lineWidth,...
          'MarkerSize', markerSize, 'MarkerFaceColor', colors(2,:));
p3 = plot(wind_change, fitness3, '-', 'Color', colors(3,:), 'LineWidth', lineWidth,...
          'MarkerSize', markerSize, 'MarkerFaceColor', colors(3,:));

% 设置坐标轴
ax = gca;
ax.FontName = 'Arial';
ax.FontSize = 12;
ax.LineWidth = 1.5;
ax.Box = 'on';
grid on;
grid minor;
ax.GridLineStyle = ':';
ax.GridAlpha = 0.3;
% ax.XLim = [min(wind_change)-0.5 max(wind_change)+0.5];
% ax.YLim = [115 140]; % 根据数据范围调整

% 标签和标题
xlabel('Degree of Wind Speed Change (%)', 'FontSize', 14, 'FontWeight', 'bold');
ylabel('Fitness (million yuan)', 'FontSize', 14, 'FontWeight', 'bold');
% title('Fitness Under Different Wind Speed Variations', 'FontSize', 16, 'FontWeight', 'bold');

% 图例
legend({'Modal 1', 'Modal 2', 'Modal 3'}, ...
       'Location', 'northwest', 'FontSize', 12, 'EdgeColor', 'none');

% 关键点标注（突出显示0%变化点）
% zero_idx = find(wind_change == 0);
% text(wind_change(zero_idx), fitness1(zero_idx), sprintf('%.1f', fitness1(zero_idx)),...
%      'VerticalAlignment','bottom', 'HorizontalAlignment','right', 'FontSize',10);
% text(wind_change(zero_idx), fitness2(zero_idx), sprintf('%.1f', fitness2(zero_idx)),...
%      'VerticalAlignment','bottom', 'HorizontalAlignment','left', 'FontSize',10);
% text(wind_change(zero_idx), fitness3(zero_idx), sprintf('%.1f', fitness3(zero_idx)),...
%      'VerticalAlignment','top', 'HorizontalAlignment','right', 'FontSize',10);

% 添加参考线
% xline(0, '--', 'Zero Change', 'LabelOrientation','horizontal', 'Color',[0.5 0.5 0.5]);

% 导出高分辨率图像
% exportgraphics(gcf, 'WindSpeed_Fitness.png', 'Resolution', 600);
