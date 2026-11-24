function [ ind ] = fuzzyclassification( f,ind_1)
queen=[1 2 3 4];
state=[s1(f),s2(f),s3(f),s4(f)];
if (length(find(state~=0))==1)         %只有一种状态
    [val ind]=max(state);
else
    record=find(state>0);
    if record(1)==ind_1               %重叠的两种存在和上次状态相同的一种
        ind=ind_1;                    %维持上次状态
    elseif record(2)==ind_1           
        ind=ind_1;
    else                               %此次状态与上次不相同
        for i=1:1:4
            j=mod(ind_1+i,4);
            if j==0
                j=4;
            end
            if queen(j)==record(1)      %按S1>S2>S3>S4>S1 选取状态
                ind=record(1);
                break;
            elseif queen(j)==record(2)
                 ind=record(2);
                 break;
            end
        end
    end
end
end

