clear all   
close all
clc
tic

sizepop=100;    %种群数量  
M_Iter=300;       %迭代次数
FJ=27;
l=0.5;
h=0.2*sizepop;%最大个体数量

%种群初始化
x(2:FJ+1)=xlsread('桂山数据.xlsx','A2:A28');
y(2:FJ+1)=xlsread('桂山数据.xlsx','B2:B28');
[~,Ir,~]=Current1();
popmax1=FJ+1;
popmin2=0;
popmax2=6000;
popmin3=1;
popmax3=6;
popmax=zeros(1,FJ);
for i=1:FJ
    popmax(i)=(popmax1-i)*i;
end
popmin=1;
c1 = 2;
c2 = 2;
w=0.9;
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
    [uu,vv,order,A1,ii1]=start1();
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
%计算初始适应度值
fitness = zeros(sizepop,1);
for i = 1:sizepop
   [S2b{i},rb{i},fitness(i),~,~,~,~,~]=  fit_ao(pop(i,:),Ir,x,y);
   for k=1:length(rb{i}(1,:))
        K{i}(rb{i}(1,k),rb{i}(2,k))=S2b{i}(k);
        K{i}(rb{i}(2,k),rb{i}(1,k))=S2b{i}(k);
    end
end
 [GBestF, ~]= min(fitness);%排序
curve=zeros(1,M_Iter);

pbest=pop;    %个体最佳
fitnesspbest=fitness;   %个体最佳适应度值
%% Multimodal PSO
for t = 1: M_Iter

    % 小生境分组
        [guide, sub_best_pos, sub_best_fit] = A_Wind_getSubswarmGuides(pop, fitness, K);

    for  i=1:sizepop
            V(i,:) = (1-t/M_Iter )*V(i,:) + c1*rand*(pbest(i,:) - pop(i,:))+c2*(guide(i,:) - pop(i,:))*rand;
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

            [S2b{i},rb{i},fitness(i),~,~,~,~,~]=fit_ao(pop(i,:),Ir,x,y);
            for k=1:length(rb{i}(1,:))
               K{i}(rb{i}(1,k),rb{i}(2,k))=S2b{i}(k);
               K{i}(rb{i}(2,k),rb{i}(1,k))=S2b{i}(k);
            end
            if fitness(i) < fitnesspbest(i)
               pbest(i,:) = pop(i,:);
               fitnesspbest(i) = fitness(i);
            end
            if fitness(i) < GBestF
               GBestF = fitness(i);
            end      
    end

    curve(t) = GBestF;  

    if mod(t,10)==0
        display(['At iteration ', num2str(t), ' the best solution fitness is ', num2str(GBestF)]);
    end

   
end   
[guide, sub_best_pos, sub_best_fit] = A_Wind_getSubswarmGuides(pop, fitness, K);

%% figure
figure(1)
% subplot(3,3,N)
plot(curve)
title(['适应度曲线 ' '终止次数=' num2str(M_Iter)]);
xlabel('进化代数');
ylabel('适应度')
box off
for i=1:size(sub_best_pos,1)
[S2b,rb,~,Zb(i),Cb(i),Srb,Llb(i),LPb(i)] = fit_ao(sub_best_pos(i,:),Ir,x,y);
x(1)=sub_best_pos(i,FJ+1);
y(1)=sub_best_pos(i,FJ+2);

 figure(i+1)
scatter(x(2:FJ+1),y(2:FJ+1),5,'k');
hold on;
scatter(x(1),y(1),'g','filled');
 for  ii=1:length(x)
 text(x(ii),y(ii),num2str(ii));
 end
 K=zeros(FJ+1,FJ+1);
for i=1:length(rb(1,:))
    K(rb(1,i),rb(2,i))=1;
end
T1=zeros(FJ+1,FJ+1);
a1=find(S2b==1);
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
a2=find(S2b==2);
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
a3=find(S2b==3);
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
a4=find(S2b==4);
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
a5=find(S2b==5);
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
a6=find(S2b==6);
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
for i=1:length(Srb)-1
Srb(i)=Srb(i+1);
end

end
  toc