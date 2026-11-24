clear all   
close all
clc
tic

sizepop=100;    % 种群数量  
M_Iter=1000;     % 迭代次数
FJ=27;
npeaks=10;
h=0.2;
min_dist=0.2;
l=1;

% 种群初始化
x(2:FJ+1)=xlsread('桂山数据.xlsx','A2:A28');
y(2:FJ+1)=xlsread('桂山数据.xlsx','B2:B28');
[~,Ir,~]=Current1();
popmax1=FJ+1;
popmin2=0;
popmax2=6000;
popmin3=1;
popmax3=6;
popmax=zeros(1,FJ);
Vmax1=50;
Vmin1=-50; 
% Vmax2=1000;
% Vmin2=-1000; 
% Vmax3=2;
% Vmin3=-2;
Vmax2=500;
Vmin2=-500; 
Vmax3=1;
Vmin3=-1;
for i=1:FJ
    popmax(i)=(popmax1-i)*i;
end
popmin=1;

% NASPSO参数设置
w = 0.729;   % 基础惯性权重 (从NASPSO获取)
c1 = 1.49445;  % 认知系数 (从NASPSO获取)
c2 = 1.49445;  % 社会系数 (从NASPSO获取)

% 初始化种群和速度
for i = 1:sizepop
%      for j=1:FJ
%          pop(i,j)=round(popmin+(popmax(j)-popmin)*rand);  %随机初始化电缆连接
%      end
%      for j=FJ+1:FJ+2
%          pop(i,j)=popmin2+(popmax2-popmin2)*rand;  %随机初始化变电站位置
%      end
%      for j=FJ+3:2*FJ+2
%          pop(i,j)=round(popmin3+(popmax3-popmin3)*rand);  %随机初始化电缆型号
%      end  
    [uu,vv,order,A1,ii1]=start();
    [S1] = mst2(uu,vv,order,Ir);
    for k1=1:FJ
        S3((find(A1(2,:)==k1+1)))=S1(k1);
    end
    for j=1:FJ
        pop(i,j)=order(j);  %由MST解初始化
    end
        pop(i,FJ+1)=uu;  %中心位置初始化
        pop(i,FJ+2)=vv;
        pop(i,FJ+3:2*FJ+2)=S3; 
        V(i,1:FJ)=100*rand(1,FJ)-50; %随机初始化速度
        V(i,FJ+1:FJ+2)=1000*rand(1,2)-500; 
        V(i,FJ+3:2*FJ+2)=2*rand(1,FJ)-1;
end

% 计算初始适应度值
fitness = zeros(sizepop,1);
for i = 1:sizepop
   [S2b{i},rb{i},fitness(i),~,~,~,~,~] = fit_ao(pop(i,:),Ir,x,y);
   for k=1:length(rb{i}(1,:))
        K{i}(rb{i}(1,k),rb{i}(2,k))=S2b{i}(k);
        K{i}(rb{i}(2,k),rb{i}(1,k))=S2b{i}(k);
    end
end

[GBestF, gbest_idx] = min(fitness);
curve=zeros(1,M_Iter);

pbest=pop;      % 个体最佳
fitnesspbest=fitness; % 个体最佳适应度值
fitnesspbest=fitnesspbest';
gbest = pop(gbest_idx,:); % 全局最佳位置

        

%% 使用NASPSO算法改进的主循环
for t = 1:M_Iter


 % 计算适应度标准化(用于NASPSO引导策略)
    max_fit = max(fitnesspbest);
    min_fit = min(fitnesspbest);
    norm_fit = (fitnesspbest-min_fit) / (max_fit - min_fit + 1e-10);
    dif_matrix = zeros(sizepop);
    norm_dif=zeros(sizepop);
    attraction=zeros(sizepop);
        for k = 1:sizepop
            
            % Calculate attraction to all other particles
            dif_matrix(k,:) = cal_dif(K, pbest, k, Ir);
            norm_dif(k,:) = (dif_matrix(k,:)-min(dif_matrix(k,:))) /(max(dif_matrix(k,:))-min(dif_matrix(k,:)));
            attraction(k,:)=dif_matrix(k,:).*norm_fit;
        end



    % 物种形成
        seeds_idx=[];
        remaining_pop = 1:sizepop;
        remaining_fit = fitnesspbest;
        
        while ~isempty(remaining_pop)
            [~, best_idx] = min(remaining_fit);
            seed=remaining_pop(best_idx);
            seeds_idx=[seeds_idx;seed];
            remaining_pop(best_idx) = [];
            remaining_fit(best_idx) = [];
            
            % 移除该物种成员
            dists = zeros(1,length(remaining_pop));
            att=[];
            for i=1:length(remaining_pop)
                % dists(i)=norm_dif(seed,remaining_pop(i));
                att(i)=attraction(seed,remaining_pop(i));
            end
            % radius=min(dists)+h*(max(dists)-min(dists));
            %radius=0.5;
            % members = dists < radius;
            % remaining_pop(members) = [];
            % remaining_fit(members) = [];
            k = adaptive_niche_size(att,t,M_Iter);
            
            k=round(k);
            if ~isempty(k)
                [~,members] = mink(att,k);
                remaining_pop(members) = [];
                remaining_fit(members) = [];
            else
                remaining_pop = [];
                remaining_fit = [];
            end
        end


    for i=1:sizepop
        
        
       % Select social guide from niche members
           % 找到最近的物种中心
            if ~isempty(seeds_idx)
                if t<=l*M_Iter
                    attract=attraction(seeds_idx,i);
                    [~, nearest_seed] = min(attract);
                    guide = pbest(seeds_idx(nearest_seed),:);
                else
                    [~,id]=min(attraction(:,i));
                    guide=pbest(id,:);
                end
            else
                guide = gbest;
            end
            
            % Update velocity
            V(i,:) = w*V(i,:) + c1*rand*(pbest(i,:) - pop(i,:))+c2*(guide - pop(i,:))*rand;
            V(i,find(V(i,1:FJ)>Vmax1))=Vmax1;               % Velocity restriction
            V(i,find(V(i,1:FJ)<Vmin1))=Vmin1;
            V(i,find(V(i,FJ+1:FJ+2)>Vmax2)+FJ)=Vmax2;
            V(i,find(V(i,FJ+1:FJ+2)<Vmin2)+FJ)=Vmin2;
            V(i,find(V(i,FJ+3:2*FJ+2)>Vmax3)+FJ+2)=Vmax3;
            V(i,find(V(i,FJ+3:2*FJ+2)<Vmin3)+FJ+2)=Vmin3;
        
                for m=1:FJ
                    pop(i,m)=round(pop(i,m)+V(i,m));
                end
                for m=FJ+1:FJ+2
                    pop(i,m)=pop(i,m)+V(i,m);
                end
                for m=FJ+3:2*FJ+2
                    pop(i,m)=round(pop(i,m)+V(i,m));
                end
                for k=1:FJ
                    if pop(i,k)>popmax(k)
                       pop(i,k)=popmax(k);
                    elseif pop(i,k)<popmin
                           pop(i,k)=popmin;
                    end       
                end
                for k=FJ+1:FJ+2
                    if pop(i,k)>popmax2
                       pop(i,k)=popmax2;
                    elseif pop(i,k)<popmin2
                           pop(i,k)=popmin2;
                    end
                end
                for k=FJ+3:2*FJ+2
                    if pop(i,k)>popmax3
                       pop(i,k)=popmax3;
                    elseif pop(i,k)<popmin3
                           pop(i,k)=popmin3;
                    end
                end        
        
        % 计算新适应度
        [S2b{i},rb{i},fitness(i),~,~,~,~,~] = fit_ao(pop(i,:),Ir,x,y);
        
        
        % 更新个体最优
        if fitness(i) < fitnesspbest(i)
            pbest(i,:) = pop(i,:);
            fitnesspbest(i) = fitness(i);
            for k=1:length(rb{i}(1,:))
                K{i}(rb{i}(1,k),rb{i}(2,k)) = S2b{i}(k);
                K{i}(rb{i}(2,k),rb{i}(1,k)) = S2b{i}(k);
            end
        end
        
        % 更新全局最优
        if fitness(i) < GBestF
            GBestF = fitness(i);
            gbest = pop(i,:);
        end
    end
    
    % 周期性重初始化策略(每20代重初始化最差10%的粒子)
    if mod(t,20) == 0 && t <=0.5* M_Iter
        [~, idx] = sort(fitnesspbest, 'descend');
        reset_num = max(2, round(sizepop*0.1));

        for i=1:reset_num
            [uu,vv,order,A1,ii1]=start1();
            [S1] = mst2(uu,vv,order,Ir);
            for k1=1:FJ
                S3((find(A1(2,:)==k1+1)))=S1(k1);
            end
            for j=1:FJ
                pbest(idx(i),j)=order(j);
            end
            pbest(idx(i),FJ+1)=uu;
            pbest(idx(i),FJ+2)=vv;
            pbest(idx(i),FJ+3:2*FJ+2)=S3;
            V(idx(i),1:FJ)=100*rand(1,FJ)-50; %随机初始化速度
            V(idx(i),FJ+1:FJ+2)=1000*rand(1,2)-500; 
            V(idx(i),FJ+3:2*FJ+2)=2*rand(1,FJ)-1;
        end
    end
    
    curve(t) = GBestF;
    
    if mod(t,10)==0
        display(['At iteration ', num2str(t), ' the best solution fitness is ', num2str(GBestF)]);
    end
end

% %% 获取最终解集 - 使用NASPSO的解提取方法
% [guides, subswarm_best_positions, subswarm_best_fitness] = A_Wind_getSubswarmGuides(pbest, fitnesspbest,K);
% 
%% 可视化部分(保持不变)
figure(1)
plot(curve)
title(['适应度曲线 ' '终止次数=' num2str(M_Iter)]);
xlabel('进化代数');
ylabel('适应度')
box off

for i=1:length(seeds_idx)
    [S2b,rb,~,~,~,Srb,~,~] = fit_ao(pbest(seeds_idx(i),:),Ir,x,y);
    for j=1:length(Srb)-1
        Srb(j)=Srb(j+1);
    end
    x(1)=pbest(seeds_idx(i),FJ+1);
    y(1)=pbest(seeds_idx(i),FJ+2);

    figure(i+1)
    scatter(x(2:FJ+1),y(2:FJ+1),5,'k');
    hold on;
    scatter(x(1),y(1),'g','filled');
    for ii=1:length(x)
        text(x(ii),y(ii),num2str(ii));
    end
    K=zeros(FJ+1,FJ+1);
    for j=1:length(rb(1,:))
        K(rb(1,j),rb(2,j))=1;
    end

    T1=zeros(FJ+1,FJ+1);
a1=find(Srb==1);
b1=[];
for i=1:length(a1)
b1=[b1,(find(rb(2,:)==a1(i)+1))];
end
if ~isempty(b1)
for i=1:length(b1)
T1(rb(1,b1(i)),rb(2,b1(i)))=1;
end
end
gplot(T1,[x',y'],'b');
T2=zeros(FJ+1,FJ+1);
a2=find(Srb==2);
b2=[];
for i=1:length(a2)
b2=[b2,(find(rb(2,:)==a2(i)+1))];
end
if ~isempty(b2)
for i=1:length(b2)
T2(rb(1,b2(i)),rb(2,b2(i)))=1;
end
end
gplot(T2,[x',y'],'g');
T3=zeros(FJ+1,FJ+1);
a3=find(Srb==3);
b3=[];
for i=1:length(a3)
b3=[b3,(find(rb(2,:)==a3(i)+1))];
end
if ~isempty(b3)
for i=1:length(b3)
T3(rb(1,b3(i)),rb(2,b3(i)))=1;
end
end
gplot(T3,[x',y'],'m');
T4=zeros(FJ+1,FJ+1);
a4=find(Srb==4);
b4=[];
for i=1:length(a4)
b4=[b4,(find(rb(2,:)==a4(i)+1))];
end
if ~isempty(b4)
for i=1:length(b4)
T4(rb(1,b4(i)),rb(2,b4(i)))=1;
end
end
gplot(T4,[x',y'],'y');
T5=zeros(FJ+1,FJ+1);
a5=find(Srb==5);
b5=[];
for i=1:length(a5)
b5=[b5,(find(rb(2,:)==a5(i)+1))];
end
if ~isempty(b5)
for i=1:length(b5)
T5(rb(1,b5(i)),rb(2,b5(i)))=1;
end
end
gplot(T5,[x',y'],'r');
T6=zeros(FJ+1,FJ+1);
a6=find(Srb==6);
b6=[];
for i=1:length(a6)
b6=[b6,(find(rb(2,:)==a6(i)+1))];
end
if ~isempty(b6)
for i=1:length(b6)
T6(rb(1,b6(i)),rb(2,b6(i)))=1;
end
end
gplot(T6,[x',y'],'k');

end

toc


  %% 差异度计算
function  dif_matrix = cal_dif(K,pop,i,Ir)
    sizepop=size(pop,1);
    FJ=size(pop,2)/2-1;
    dif_matrix=zeros(1,sizepop);
    % for i=1:sizepop
        dif1=zeros(1,sizepop);%拓扑差异度
        dif2=zeros(1,sizepop);%拓扑差异度
        dp=zeros(1,sizepop);  %变电站位置差异
        for j=1:sizepop
            if j==i
                dif_matrix(j)=nan;
            else

            for p=1:FJ+1
                for q=p:FJ+1
                    if (K{i}(p,q)*K{j}(p,q)==0)&&(K{i}(p,q)+K{j}(p,q)>0)
                        dif1(j)=dif1(j)+1;%风机排布差异
                        % if K{i}(p,q)~=K{j}(p,q)
                        %    dif2(j)=dif2(j)+1;%电缆选型差异
                        % end
                    end
                end
            end
            dp(j)=sqrt((pop(i,FJ+1)-pop(j,FJ+1))^2+(pop(i,FJ+2)-pop(j,FJ+2))^2);
            % if dif1(j)==0
            %     dp(j)=0;
            % end
            %elec_diff(j) = norm(Ir(pop(i,1:FJ)) - Ir(pop(j,1:FJ))) / max(Ir);
            end 
        end
        for j=1:sizepop
            if j==i
                dif_matrix(j)=nan;
            else
                dif_matrix(j)=((dif1(j)-min(dif1))/(max(dif1)-min(dif1)))+((dp(j)-min(dp))/(max(dp)-min(dp)));
                % dif_matrix(j)=((dif1(j)-min(dif1))/(max(dif1)-min(dif1)));
            end
        end
    % end
end

% function dif_matrix = cal_dif(K, pop, i)
%     sizepop = size(pop,1);
%     FJ = size(pop,2)/2-1;
%     dif_matrix = zeros(1,sizepop);
% 
%     for j = 1:sizepop
%         if j == i
%             dif_matrix(j) = nan;
%             continue;
%         end
% 
%         % 拓扑差异度计算
%         dif1 = 0;
%         for p = 1:FJ+1
%             for q = p:FJ+1
%                 if (K{i}(p,q)*K{j}(p,q)==0) && (K{i}(p,q)+K{j}(p,q)>0)
%                     dif1 = dif1 + 1;
%                 end
%             end
%         end
%         %dif1 = sum(sum(K{i} ~= K{j}));  % 计算两邻接矩阵不相同的元素个数
% 
%         % 变电站位置差异
%         dp = sqrt((pop(i,FJ+1)-pop(j,FJ+1))^2 + (pop(i,FJ+2)-pop(j,FJ+2))^2);
% 
%         % 安全归一化
%         max_dif1 = max(dif1(:));
%         min_dif1 = min(dif1(:));
%         if max_dif1 ~= min_dif1
%             norm_dif1 = (max_dif1 - dif1) / (max_dif1 - min_dif1);
%         else
%             norm_dif1 = zeros(size(dif1));
%         end
% 
%         max_dp = max(dp(:));
%         min_dp = min(dp(:));
%         if max_dp ~= min_dp
%             norm_dp = (max_dp - dp) / (max_dp - min_dp);
%         else
%             norm_dp = zeros(size(dp));
%         end
% 
%         % 组合差异度 (可根据需要调整权重)
%         dif_matrix(j) = norm_dif1 +  norm_dp;
%     end
% end
% 





function [unique_sols, unique_fits] = filter_solutions(solutions, fitness, min_distance, Ir,x,y)
    if isempty(solutions)
        unique_sols = [];
        unique_fits = [];
        return;
    end
    
    [sorted_fit, idx] = sort(fitness);
    sorted_sols = solutions(idx,:);
    
    unique_sols = sorted_sols(1,:);
    unique_fits = sorted_fit(1);
    unique_idx = 1;

    for i=1:length(unique_fits)
    [S2b{i},rb{i},~,~,~,~,~,~] = fit_ao(sorted_sols(i,:),Ir,x,y);
        for k=1:length(rb{i}(1,:))
            K{i}(rb{i}(1,k),rb{i}(2,k)) = S2b{i}(k);
            K{i}(rb{i}(2,k),rb{i}(1,k)) = S2b{i}(k);
        end
    end


dif_matrix=zeros(length(sorted_fit));
for i=1:length(sorted_fit)
    dif_matrix(i,:) = cal_dif(K, sorted_sols, i);
    dif_matrix(i,:) = (max(dif_matrix(i,:))-dif_matrix(i,:))/(max(dif_matrix(i,:))-min(dif_matrix(i,:)));
end
    for i = 2:size(sorted_sols,1)
        dists=dif_matrix(i,:);
        if all(dists(unique_idx) > min_distance)
            unique_sols = [unique_sols; sorted_sols(i,:)];
            unique_fits = [unique_fits; sorted_fit(i)];
            unique_idx = [unique_idx,i];
        end
    end
end

function seeds = get_species_seeds(pop, fitness, radius)
    seeds = [];
    remaining_pop = pop;
    remaining_fit = fitness;
    
    while ~isempty(remaining_pop)
        [~, best_idx] = min(remaining_fit);
        seed = remaining_pop(best_idx,:);
        seeds = [seeds; seed];
        
        dists = pdist2(seed, remaining_pop);
        remaining_pop(dists < radius,:) = [];
        remaining_fit(dists < radius) = [];
    end
end
function k = niche_size_method(distances)
    % 计算局部密度（如使用高斯核密度）
    sigma = median(distances); % 带宽
    densities = exp(-(distances.^2)/(2*sigma^2));
    
    % 找密度突降点
    sorted_densities = sort(densities, 'descend');
    diff_dens = diff(sorted_densities);
    [~, k] = max(abs(diff_dens)); 
    k = max(1, min(k, length(distances)/3)); % 限制范围
end
function k = adaptive_niche_size(attraction, t, maxGen)
    % 随迭代次数动态调整基础大小
    base_size = max(2, round(length(attraction)*(0.3 - 0.2*t/maxGen))); 
    
    % 基于吸引力的标准差调整
    sigma = std(attraction);
    adj_factor = 1 + tanh(2*(sigma-0.5));  % 自适应调整因子
    
    k = round(base_size * adj_factor);
    k = min(max(k, 3), length(attraction)/2);  % 合理边界
end
